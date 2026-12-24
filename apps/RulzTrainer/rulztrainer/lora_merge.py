"""Merge LoRAs into the diffusion model's own weights as it loads (TrainConfig.merge_loras).

Each row {"path", "strength", "expert"} is merged in list order, at its own strength, into every transformer the run
loads (the training model, its replicas, the probe worker's, a check run's, the sampling model): the result is the
model ComfyUI builds when it loads those LoRAs first, so a LoRA trained on top of it is meant to be used the same way.
Nothing is written to disk: the merge runs in memory on every load, on this PC or a rented one. The saved LoRA holds
only what this run trains; its metadata names the merged files (metadata(), rulztrainer_merged_loras).

How a load merges: Arch.get_transformer (the only way a transformer is loaded; families implement _get_transformer)
opens a merge context for the config's rows (load_merged), the family's loader builds the model, and
moss.single_file.install_state (and PAN 2's own install) asks the context for each Linear as it installs it
(install_plan): a layer a LoRA reaches is merged in fp32 BEFORE it is quantized on load (int8 / int8_convrot / nvfp4),
and a layer the file holds already quantized is dequantized, merged and quantized once more to its target format.
Everything the install did not see (norms, convs, SDXL's UNet, fp32 islands loaded after the install) is merged when
the loader returns (finish), into the float weights, or a quantized layer dequantized and requantized. The model is
then stamped with the merge's identity (require_merged checks it). A file that reaches no layer of the model stops the
load (the training model's and a separate sampling model's alike); one that reaches only some of it is a warning.

The merge math is ComfyUI's (comfy/weight_adapter, comfy/lora.calculate_weight): LoRA up @ down x alpha / rank (a conv
LoRA reshaped to the kernel), LoKr kron(w1, w2) reshaped to the weight x scale, LoHa (w1a @ w1b) * (w2a @ w2b) x
alpha / rank, full weight `diff`, bias `diff_b`, a norm's w_norm / b_norm, and DoRA's weight_decompose against the
running weight (output axis when dora_scale's first dimension is the layer's out_features, else the input axis, as
ComfyUI tells them apart).
Refused: GLoRA (depends on the input), Tucker LoKr / LoHa / LoCon (lokr_t2, hada_t1 / t2, lora_mid), OFT / BOFT
(rotations), combined adapter files (OFT + LoRA and the three kinds with a LoKr part), PEFT's DoRA magnitude vector, a 1-D DoRA scale on a square layer whose convention the
file does not state, a file the family's converter (extra_lora_converter) does not carry whole (_converted).
Text-encoder entries (lora_te*, text_encoder*, te1 / te2, clip_* ...) are counted and not merged.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import threading
from pathlib import Path

import torch
from torch import nn

log = logging.getLogger("rulztrainer")

EXPERTS = ("both", "high", "low")  # "high" / "low": Wan 2.2 A14B's experts only
META_KEY = "rulztrainer_merged_loras"  # a saved LoRA's metadata: JSON identity() of the merged LoRAs
STAMP = "rz_merged_loras"  # attribute of a loaded model: the identity() of what was merged into it
NOTES = "rz_merge_notes"  # attribute of a loaded model: the merge's warnings (partial fits, text-encoder entries)

# keys of a LoRA file that belong to a text encoder (by the file's own prefix: a DiT's txt_in / text_fusion layers
# are diffusion-model layers and merge)
TE_PREFIXES = ("lora_te", "text_encoder", "text_encoders.", "te.", "te1.", "te2.", "te3.", "te_", "clip_", "clip.",
               "t5xxl.", "t5.", "cond_stage_model.", "conditioner.", "text_model.")
_LORA_PARTS = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight")
_LOKR_PARTS = (".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b")
_LOHA_PARTS = (".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b")
_WEIGHT_DIFFS = (".diff", ".w_norm")  # a full weight offset (a norm's: w_norm, LyCORIS' norm module)
_BIAS_DIFFS = (".diff_b", ".b_norm")
_KNOWN = _LORA_PARTS + _LOKR_PARTS + _LOHA_PARTS + _WEIGHT_DIFFS + _BIAS_DIFFS + (".alpha", ".dora_scale")
_TUCKER = (".lokr_t1", ".lokr_t2", ".hada_t1", ".hada_t2", ".lora_mid.weight")
_ROTATIONS = (".oft_blocks", ".oft_diag", ".oft_R", ".oft_r", ".oft_r.weight", ".boft_R")
_GLORA = (".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight")

_LOCAL = threading.local()  # .stack: the open merge contexts of this thread (load_merged / load_sample)
_HASHES: dict[tuple, str] = {}  # (path, size, mtime_ns) -> sha256
_HASH_LOCK = threading.Lock()
_LOGGED: set[str] = set()  # warnings already logged by this process (a replica load repeats its model's)


# ---------------------------------------------------------------- the config's rows


def rows(cfg) -> list[dict]:
    """cfg.merge_loras normalized: [{"path": str, "strength": float, "expert": "both" | "high" | "low"}], in list
    order, rows with an empty path left out. Raises ValueError for a malformed row (not a dict, a strength that is not
    a finite number, an unknown expert)."""
    raw = getattr(cfg, "merge_loras", None)
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"merge_loras must be a list of {{path, strength, expert}} rows, not {type(raw).__name__}")
    out = []
    for i, row in enumerate(raw, 1):
        if not isinstance(row, dict):
            raise ValueError(f"merge_loras row {i} is not a {{path, strength, expert}} row: {row!r}")
        path = str(row.get("path") or "").strip()
        if not path:
            continue
        strength = row.get("strength", 1.0)
        strength = 1.0 if strength is None or strength == "" else strength
        try:
            if isinstance(strength, bool):
                raise ValueError
            strength = float(strength)
        except (TypeError, ValueError):
            raise ValueError(f"merge_loras row {i} ({Path(path).name}): strength must be a number, not "
                             f"{row.get('strength')!r}") from None
        if not math.isfinite(strength):
            raise ValueError(f"merge_loras row {i} ({Path(path).name}): strength must be a finite number, not "
                             f"{strength}")
        expert = str(row.get("expert") or "both").strip().lower()
        if expert not in EXPERTS:
            raise ValueError(f"merge_loras row {i} ({Path(path).name}): expert must be one of {list(EXPERTS)}, not "
                             f"{row.get('expert')!r}")
        out.append({"path": path, "strength": strength, "expert": expert})
    return out


def _label(i: int, path: str) -> str:
    return f"Merge LoRA {i} ({Path(path).name})"


# ---------------------------------------------------------------- what a file holds (keys only)


def is_te_key(key: str) -> bool:
    """A LoRA key that belongs to a text encoder (by its prefix)."""
    return key.lower().startswith(TE_PREFIXES)


def dora_hint(meta: dict) -> str | None:
    """The DoRA axis a file's metadata states: "input" (this trainer's rulztrainer_dora, LyCORIS' wd_on_output false),
    "output" (wd_on_output true) or None."""
    if "input axis" in str(meta.get("rulztrainer_dora", "")):
        return "input"
    try:
        args = json.loads(meta.get("ss_network_args") or "{}")
    except ValueError:
        return None
    if isinstance(args, dict) and "wd_on_output" in args:
        v = args["wd_on_output"]
        on = v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes")
        return "output" if on else "input"
    return None


def dora_axis(scale_shape, out_features: int, in_features: int, hint: str | None) -> str | None:
    """ComfyUI's weight_decompose axis for a dora_scale: "output" when its first dimension is out_features, else
    "input"; a 1-D scale on a square layer is not told apart that way (no dimension of its own), so the file's
    metadata decides (hint), and None when it does not say."""
    shape = tuple(int(s) for s in scale_shape)
    if len(shape) >= 2:
        return "output" if shape[0] == out_features else "input"
    if len(shape) != 1:
        return None
    if out_features == in_features:
        return hint
    if shape[0] == out_features:
        return "output"
    return "input" if shape[0] == in_features else None


def _stem_of(key: str, parts) -> str | None:
    return next((key[: -len(p)] for p in parts if key.endswith(p)), None)


def classify(keys, meta: dict, shapes: dict | None = None) -> dict:
    """What a LoRA file's keys hold, from the keys alone: {"te": text-encoder keys, "refused": [why], "entries":
    diffusion-model entries (a layer's change, a bias offset), "stems": {stem: kind}}. refused is non-empty for a file
    that cannot be merged (a kind the merge does not apply, a half entry, a key it does not know). shapes: {key: shape}
    for the DoRA scales and LoRA factors, when the caller read them (a 1-D DoRA scale on a plain LoRA's square layer
    is refused unless the metadata states its axis; on a LoKr / LoHa the load decides, from the layer's own shape)."""
    from . import lora as L

    keys = list(keys)
    refused: list[str] = []
    if any(L.is_combined_key(k) for k in keys):  # either layout: rz_ (OFT + LoRA) or rz2_ (the kinds with a LoKr part)
        return {"te": [], "refused": ["a combined adapter file (OFT + LoRA, OFT + LoKr, LoRA + LoKr or OFT + LoRA + LoKr: "
                                      "rz_ / rz2_ key prefixes): the merge does not read its parts, and an OFT part "
                                      "rotates each layer's output, which no added weight reproduces; merge only plain "
                                      "LoRA, LoKr, LoHa or diff files"], "entries": 0, "stems": {}}
    te = [k for k in keys if is_te_key(k)]
    rest = [k for k in keys if not is_te_key(k)]
    have = set(rest)

    def first(what, found):
        if found:
            refused.append(f"{len(found)} {what} (e.g. {found[0]})")

    first("PEFT DoRA magnitude entries (lora_magnitude_vector: PEFT's DoRA convention, not ComfyUI's dora_scale)",
          [k for k in rest if ".lora_magnitude_vector" in k])
    first("Tucker-decomposed entries (lokr_t2 / hada_t1 / hada_t2 / lora_mid): not merged",
          [k for k in rest if k.endswith(_TUCKER)])
    first("OFT / BOFT rotation entries (oft_blocks / oft_diag): a rotation of the layer's output is not an added "
          "weight", [k for k in rest if k.endswith(_ROTATIONS)])
    glora = sorted({k[: -len(".a1.weight")] for k in rest if k.endswith(".a1.weight")
                    and all(f"{k[: -len('.a1.weight')]}{p}" in have for p in _GLORA)})
    first("GLoRA entries (W @ a1 @ a2 + b1 @ b2 depends on the base weights' input; not merged)", glora)
    glora_keys = {f"{s}{p}" for s in glora for p in _GLORA}
    unknown = [k for k in rest if not k.endswith(_KNOWN) and k not in glora_keys and ".lora_magnitude_vector" not in k
               and not k.endswith(_TUCKER) and not k.endswith(_ROTATIONS)]
    first("keys of a kind the merge does not know", unknown)

    stems: dict[str, str] = {}
    for k in rest:
        if (s := _stem_of(k, _LORA_PARTS)) is not None:
            if not (f"{s}.lora_down.weight" in have and f"{s}.lora_up.weight" in have) and \
                    not (f"{s}.lora_A.weight" in have and f"{s}.lora_B.weight" in have):
                refused.append(f"half a LoRA entry ({k} without its other factor)")
            stems[s] = "lora"
        elif (s := _stem_of(k, _LOKR_PARTS)) is not None:
            for w in ("lokr_w1", "lokr_w2"):
                if f"{s}.{w}" not in have and not (f"{s}.{w}_a" in have and f"{s}.{w}_b" in have):
                    refused.append(f"half a LoKr entry ({s} has no {w})")
                    break
            stems[s] = "lokr"
        elif (s := _stem_of(k, _LOHA_PARTS)) is not None:
            if not all(f"{s}{p}" in have for p in _LOHA_PARTS):
                refused.append(f"half a LoHa entry ({s} misses one of hada_w1_a / w1_b / w2_a / w2_b)")
            stems[s] = "loha"
    for k in rest:
        if k.endswith(".dora_scale"):
            s = k[: -len(".dora_scale")]
            if s not in stems:
                refused.append(f"a DoRA scale with no LoRA / LoKr / LoHa entry of its own ({k})")
            elif stems[s] == "lora" and shapes is not None and len(shapes.get(k, ())) == 1 and dora_hint(meta) is None:
                # (a LoKr / LoHa stem's layer shape is not in the header: the load decides with the real weight)
                down, up = shapes.get(f"{s}.lora_down.weight", shapes.get(f"{s}.lora_A.weight")), \
                    shapes.get(f"{s}.lora_up.weight", shapes.get(f"{s}.lora_B.weight"))
                if down is None or up is None or len(up) < 1 or len(down) < 2 or \
                        dora_axis(shapes[k], up[0], down[1], None) is None:  # (a conv's input axis: in_channels)
                    refused.append(f"a 1-D DoRA scale whose axis (input or output) the file does not state ({k}); "
                                   "ComfyUI reads [out, 1] as the output axis and [1, in] as the input axis")
    entries = len(stems) + sum(1 for k in rest if k.endswith(_WEIGHT_DIFFS + _BIAS_DIFFS))
    seen, out = set(), []
    for r in refused:  # one line per reason
        if r not in seen:
            seen.add(r)
            out.append(r)
    return {"te": te, "refused": out, "entries": entries, "stems": stems}


def _read_header(path: str) -> tuple[list[str], dict, dict]:
    """(keys, metadata, {key: shape} of the DoRA scales and LoRA factors) of a safetensors file, tensors not read."""
    from safetensors import safe_open

    with safe_open(str(Path(path).expanduser()), "pt") as f:
        keys = list(f.keys())
        meta = f.metadata() or {}
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys
                  if k.endswith((".dora_scale",) + _LORA_PARTS)}
    return keys, meta, shapes


# ---------------------------------------------------------------- checks before a run


def _arch_of(cfg, arch):
    if arch is not None:
        return arch
    from .archs import get_arch

    return get_arch(cfg)


def _spec_base(spec) -> str:
    """The family part of a modelspec.architecture, lower case with letters and digits only ("minimax-h3-image/lora"
    -> "minimaxh3image"): other trainers spell a family their own way (ai-toolkit writes "minimaxh3image/lora" for
    MiniMax-H3-Image), and no two families the trainer knows differ only in punctuation (tests check)."""
    return "".join(c for c in str(spec or "").split("/")[0].lower() if c.isascii() and c.isalnum())


def _known_specs() -> dict[str, str]:
    """{modelspec base: family label} of every family the trainer knows."""
    from .archs import _ARCHS

    return {_spec_base(cls.modelspec): (cls.label or cls.name) for cls in _ARCHS.values() if cls.modelspec}


def preflight(cfg, arch=None, check_files: bool = True) -> list[tuple[str, str]]:
    """The checks a run with merge_loras gets before it starts, is queued or is sent, reading only file headers (no
    tensors, no model): [(level, message)], level "error" (refuse) or "warning" (shown, the run may go). arch: the
    run's Arch (looked up from cfg when None). check_files=False skips everything that reads the files (existence,
    headers): for a config whose paths are on another machine. An empty list when merge_loras is empty."""
    if not getattr(cfg, "merge_loras", None):
        return []
    try:
        rs = rows(cfg)
    except ValueError as e:
        return [("error", str(e))]
    if not rs:
        return []
    out: list[tuple[str, str]] = []
    try:
        arch = _arch_of(cfg, arch)
    except Exception as e:  # noqa: BLE001 - the family is what the start checks report first
        out.append(("error", f"merge_loras: the model family could not be told ({e})"))
        arch = None
    pair = bool(getattr(arch, "expert_pair", False))
    seen: dict[str, int] = {}
    for i, r in enumerate(rs, 1):
        label = _label(i, r["path"])
        if arch is not None and r["expert"] != "both" and not pair:
            out.append(("error", f"{label}: expert {r['expert']!r} picks one of Wan 2.2 A14B's two experts; "
                                 f"{arch.label or arch.name} has one model (use both)"))
        if r["strength"] == 0:
            out.append(("warning", f"{label}: strength 0 merges nothing"))
        key = os.path.normcase(os.path.abspath(os.path.expanduser(r["path"])))
        if key in seen:
            out.append(("warning", f"{label}: the same file as row {seen[key]}, so it is merged twice"))
        else:
            seen[key] = i
        if check_files:
            out += _file_checks(r["path"], label, arch, cfg)
    return out


def _file_checks(path: str, label: str, arch, cfg) -> list[tuple[str, str]]:
    p = Path(path).expanduser()
    if not p.is_file():
        return [("error", f"{label}: file not found: {path}")]
    if p.suffix.lower() != ".safetensors":
        return [("error", f"{label}: not a .safetensors file")]
    try:
        keys, meta, shapes = _read_header(str(p))
    except Exception as e:  # noqa: BLE001 - any reason the header cannot be read
        return [("error", f"{label}: not a readable safetensors file ({e})")]
    out = []
    got = classify(keys, meta, shapes)
    for why in got["refused"]:
        out.append(("error", f"{label}: cannot be merged: {why}"))
    if not got["refused"] and not got["entries"]:
        what = "only text-encoder entries" if got["te"] else "no LoRA entries"
        out.append(("error", f"{label}: holds {what}, nothing for the diffusion model to merge"))
    if got["te"]:
        out.append(("warning", f"{label}: {len(got['te'])} text-encoder entries are not merged (only the diffusion "
                               "model is); a text encoder change it holds is left out"))
    if arch is not None:
        try:
            own = (arch.lora_metadata() or {}).get("modelspec.architecture", "")
        except Exception:  # noqa: BLE001 - a family whose metadata reads files not here: its plain modelspec
            own = arch.modelspec
        theirs = meta.get("modelspec.architecture", "")
        if own and theirs and _spec_base(theirs) != _spec_base(own):
            known = _known_specs()
            if _spec_base(theirs) in known:
                out.append(("error", f"{label}: made for {known[_spec_base(theirs)]} (its modelspec.architecture is "
                                     f"{theirs!r}); this run trains {arch.label or arch.name}"))
            else:
                out.append(("warning", f"{label}: its modelspec.architecture is {theirs!r}, not {own!r}: check that it "
                                       f"was made for {arch.label or arch.name}"))
        try:
            arch.check_lora_file(str(p), cfg=cfg)
        except ValueError as e:
            out.append(("error", f"{label}: {e}"))
        except Exception as e:  # noqa: BLE001 - a family check that needs what is not here yet
            out.append(("warning", f"{label}: the {arch.label or arch.name} check of this file could not run ({e})"))
    return out


# ---------------------------------------------------------------- identity (metadata, resume)


def file_sha256(path) -> str:
    """The sha256 of a file's whole content, cached by path, size and modification time."""
    p = Path(path).expanduser()
    st = p.stat()
    key = (os.path.normcase(str(p.resolve())), st.st_size, st.st_mtime_ns)
    with _HASH_LOCK:
        if key in _HASHES:
            return _HASHES[key]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _HASH_LOCK:
        _HASHES[key] = digest
    return digest


def identity(cfg) -> list[dict]:
    """What the merge was, for metadata and resume checks: [{"name": file name, "bytes": size, "sha256": content
    hash, "strength": float, "expert": str}] in list order. Never a local path."""
    out = []
    for i, r in enumerate(rows(cfg), 1):
        p = Path(r["path"]).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"{_label(i, r['path'])}: file not found: {r['path']}")
        out.append({"name": p.name, "bytes": p.stat().st_size, "sha256": file_sha256(p),
                    "strength": r["strength"], "expert": r["expert"]})
    return out


def _key(entry) -> tuple:
    return (str(entry.get("sha256", "")), int(entry.get("bytes", 0) or 0), float(entry.get("strength", 1.0)),
            str(entry.get("expert", "both")))


def same(a, b) -> bool:
    """Two identity() lists describe the same merge: the same contents (sha256, bytes), strengths and experts, in the
    same order (file names may differ: a file sent to a rented machine is renamed)."""
    a, b = list(a or []), list(b or [])
    return len(a) == len(b) and all(_key(x) == _key(y) for x, y in zip(a, b))


def describe(ident) -> str:
    """identity() as one line for a message: "a.safetensors x0.8, b.safetensors x1 (high)" or "none"."""
    if not ident:
        return "none"
    return ", ".join(f"{e.get('name', '?')} x{float(e.get('strength', 1.0)):g}"
                     + (f" ({e.get('expert')})" if e.get("expert", "both") != "both" else "") for e in ident)


def metadata(cfg, ident: list[dict] | None = None) -> dict:
    """The saved LoRA's (or fine-tune delta's) metadata entry naming the merged LoRAs: {META_KEY: JSON identity()},
    {} when nothing is merged. ident: the identity the model was merged with (stamp(), taken as it loaded), so a file
    moved or replaced while the run trains changes nothing that is saved; None reads the files now."""
    if not rows(cfg):
        return {}
    return {META_KEY: json.dumps(identity(cfg) if ident is None else ident)}


def recorded(meta: dict | None) -> list[dict] | None:
    """The merged LoRAs a saved file's metadata records (META_KEY), [] when it records none, None when unreadable."""
    raw = (meta or {}).get(META_KEY)
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else None


def recorded_in(path) -> list[dict] | None:
    """recorded() of a safetensors file's metadata; None when the file cannot be read."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), "pt") as f:
            return recorded(f.metadata() or {})
    except Exception:  # noqa: BLE001 - missing or not a safetensors file
        return None


# ---------------------------------------------------------------- reading a file for the merge


class _Change:
    """One change a file makes to one layer: what "delta" (entry: (kind, first, second, scale) as
    lora.parse_comfy_lora gives it with keep_half, dora: its dora_scale or None), "diff" (tensor: a weight offset) or
    "bias" (tensor: a bias offset). name: the layer's name as the file has it (prefix stripped)."""

    __slots__ = ("file", "name", "what", "entry", "dora", "tensor")

    def __init__(self, file, name, what, entry=None, dora=None, tensor=None):
        self.file, self.name, self.what, self.entry, self.dora, self.tensor = file, name, what, entry, dora, tensor

    @property
    def param(self) -> str:
        return "bias" if self.what == "bias" else "weight"


class _File:
    def __init__(self, idx: int, row: dict):
        self.idx, self.path, self.name = idx, row["path"], Path(row["path"]).name
        self.strength, self.expert = float(row["strength"]), row["expert"]
        self.changes: list[_Change] = []
        self.te = 0
        self.kohya = False
        self.hint: str | None = None


def _carried(t, after: list) -> bool:
    """Whether a tensor's data is still in the converted state: an output tensor that starts inside its memory (the
    same tensor renamed, or a slice of it split per part)."""
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return True
    lo = t.data_ptr()
    hi = lo + t.numel() * t.element_size()
    return any(isinstance(v, torch.Tensor) and v.numel() and v.device == t.device and lo <= v.data_ptr() < hi
               for v in after)


def _converted(before: dict, after: dict, label: str) -> dict:
    """The family's converter's result (arch.extra_lora_converter, shared with the sampling-only LoRAs), refused when
    it lost part of what the file holds: a key that is no LoRA factor or alpha (dora_scale, lokr_*, hada_*, diff,
    diff_b, w_norm, b_norm) gone without its data being carried to another key (renamed, or split per part), or a
    DoRA scale left on LoRA factors the converter rewrote, moved or removed (a fused layer's parts: the norm the
    scale was made against is not the one the merge would normalize)."""
    free = _LORA_PARTS + (".alpha",)
    out = list(after.values())
    for k, v in before.items():
        if k not in after and not k.endswith(free) and not _carried(v, out):
            raise ValueError(f"{label}: cannot be merged: the model family's conversion of LoRA files drops {k} (it "
                             "rewrites that layer's LoRA factors only)")
    factors = _LORA_PARTS + _LOKR_PARTS + _LOHA_PARTS
    stem_of = {id(v): k[: -len(".dora_scale")] for k, v in before.items() if k.endswith(".dora_scale")}
    for k, v in after.items():
        if not k.endswith(".dora_scale"):
            continue
        s, s0 = k[: -len(".dora_scale")], stem_of.get(id(v))
        now = {p: after[s + p] for p in factors if s + p in after}
        was = {p: before[s0 + p] for p in factors if s0 is not None and s0 + p in before}
        if now.keys() != was.keys() or any(now[p] is not was[p] for p in now):
            raise ValueError(f"{label}: cannot be merged: the model family's conversion of LoRA files rewrites the "
                             f"LoRA factors {k} belongs to (a fused layer's parts), so its DoRA norm no longer fits "
                             "them")
    return after


def _read_file(idx: int, row: dict, arch) -> _File:
    """A merge row's file read into its changes (the text-encoder entries counted and dropped)."""
    from safetensors.torch import load_file

    from . import lora as L

    f = _File(idx, row)
    label = _label(idx + 1, row["path"])
    keys, meta, shapes = _read_header(row["path"])
    got = classify(keys, meta, shapes)
    if got["refused"]:
        raise ValueError(f"{label}: cannot be merged: {'; '.join(got['refused'])}")
    state = {k: v for k, v in load_file(str(Path(row["path"]).expanduser())).items() if not is_te_key(k)}
    f.te = len(got["te"])
    f.hint = dora_hint(meta)
    f.kohya = any(k.startswith("lora_unet_") for k in state)
    convert = getattr(arch, "extra_lora_converter", None) if arch is not None else None
    if convert is not None:
        state = _converted(state, convert(state), label)
    peft = L.read_peft_metadata(str(Path(row["path"]).expanduser()))
    # keep_half: the entries wait in RAM while the whole base model loads, and _delta casts each to fp32
    entries = L.parse_comfy_lora(state, default_alpha=peft.get("lora_alpha"), alpha_pattern=peft.get("alpha_pattern"),
                                 keep_half=True)
    stem_of = {}
    for k in state:
        s = _stem_of(k, _LORA_PARTS + _LOKR_PARTS + _LOHA_PARTS)
        if s is not None:
            stem_of[L._module_name(s)] = s
    used_dora = set()
    for name, entry in entries.items():
        stem = stem_of.get(name)
        dora = state.get(f"{stem}.dora_scale") if stem is not None else None
        if dora is not None:
            used_dora.add(f"{stem}.dora_scale")
            dora = dora.float()
        f.changes.append(_Change(f, name, "delta", entry=entry, dora=dora))
    lost = sorted(k for k in state if k.endswith(".dora_scale") and k not in used_dora)
    if lost:
        raise ValueError(f"{label}: cannot be merged: {len(lost)} DoRA scales belong to no entry the merge reads "
                         f"(e.g. {lost[0]}: a fused layer split on load cannot keep its DoRA norm)")
    for k, v in state.items():
        if k.endswith(_WEIGHT_DIFFS):
            stem = _stem_of(k, _WEIGHT_DIFFS)
            f.changes.append(_Change(f, L._module_name(stem), "diff", tensor=v.float()))
    for k, v in state.items():
        if k.endswith(_BIAS_DIFFS):
            stem = _stem_of(k, _BIAS_DIFFS)
            f.changes.append(_Change(f, L._module_name(stem), "bias", tensor=v.float()))
    if not f.changes:
        raise ValueError(f"{label}: holds nothing for the diffusion model to merge")
    return f


# ---------------------------------------------------------------- the math (ComfyUI's)


def _delta(entry, shape) -> torch.Tensor | None:
    """A LoRA / LoKr entry's change x its scale, as a weight of `shape` (fp32), or None when it does not fit."""
    kind, first, second, scale = entry
    first, second = first.float(), second.float()
    shape = tuple(shape)
    if kind == "lora":
        down, up = first, second
        if up.dim() == 4 and tuple(up.shape[2:]) != (1, 1):
            return None
        d2, u2 = down.flatten(1), up.flatten(1)
        if u2.shape[1] != d2.shape[0]:
            return None
        if len(shape) == 2:
            if down.dim() == 4 and tuple(down.shape[2:]) != (1, 1):
                return None
            if (u2.shape[0], d2.shape[1]) != shape:
                return None
            return (u2 @ d2) * scale
        if len(shape) >= 3:
            if down.dim() == len(shape) and tuple(down.shape[1:]) != shape[1:]:
                return None
            if u2.shape[0] != shape[0] or d2.shape[1] != math.prod(shape[1:]):
                return None
            return (u2 @ d2).reshape(shape) * scale
        return None
    if kind == "lokr":
        # ComfyUI's comfy/weight_adapter/lokr.py exactly: w1 gets two kernel dims only when w2 is 4-D (a Conv2d's
        # [out2, in2, kh, kw], or a 1x1 conv's on a Linear); then kron(w1, w2).reshape(weight.shape), so a w2 kept 2-D
        # ([out2, in2 x kh x kw]: LyCORIS' decomposed w2, a LoHa built whole) and a 3-D / 5-D one (Conv1d / Conv3d: kron
        # pads w1 with leading 1s) are the product reshaped; a reshape that fails (another element count) does not fit
        w1, w2 = first, second
        if w2.dim() == 4:
            if w1.dim() < 2:
                return None
            w1 = w1[:, :, None, None]
        d = torch.kron(w1, w2)
        if d.numel() != math.prod(shape):
            return None
        return d.reshape(shape) * scale
    return None


def _decompose(w: torch.Tensor, delta: torch.Tensor, dora: torch.Tensor, strength: float, axis: str):
    """ComfyUI's weight_decompose: W + strength x ((W + delta) x dora_scale / ||.|| - W), the norm of the original
    weight per output row (axis "output") or of W + delta per input column (axis "input"), plus fp32's eps."""
    from .lora import DORA_EPS

    calc = w + delta
    if axis == "output":
        norm = w.reshape(w.shape[0], -1).norm(dim=1, keepdim=True).reshape(w.shape[0], *[1] * (w.dim() - 1))
    else:
        norm = (calc.transpose(0, 1).reshape(calc.shape[1], -1).norm(dim=1, keepdim=True)
                .reshape(calc.shape[1], *[1] * (calc.dim() - 1)).transpose(0, 1))
    norm = norm + DORA_EPS
    scale = dora.to(w.device, torch.float32)
    if scale.numel() != norm.numel():
        return None
    calc = calc * (scale.reshape(norm.shape) / norm)
    if strength == 1.0:
        return calc
    return w + strength * (calc - w)


def _apply_weight(w: torch.Tensor, ch: _Change) -> torch.Tensor | None:
    """The fp32 weight with one change merged at its file's strength, or None when the change does not fit. At
    strength 0 every fit check runs and w comes back as it was."""
    s = ch.file.strength
    if ch.what == "diff":
        t = ch.tensor
        if tuple(t.shape) != tuple(w.shape):
            return None
        return w if s == 0 else w.add_(t.to(w.device, torch.float32), alpha=s)
    delta = _delta(ch.entry, w.shape)
    if delta is None:
        return None
    delta = delta.to(w.device)
    if ch.dora is None:
        return w if s == 0 else w.add_(delta, alpha=s)
    # ComfyUI's input axis has one norm per input channel: w.shape[1] (a conv's in_channels, not in x kh x kw)
    axis = dora_axis(ch.dora.shape, w.shape[0], w.shape[1], ch.file.hint)
    if axis is None:
        raise ValueError(f"{ch.file.name}: the DoRA scale of {ch.name} is 1-D on a square layer and the file does not "
                         "say which axis it is on; it cannot be merged")
    got = _decompose(w, delta, ch.dora, s, axis)
    return w if got is not None and s == 0 else got


# ---------------------------------------------------------------- the context, its plans and the install hook


class _Plan:
    """The changes that land on one model (a transformer, or one Wan 2.2 A14B expert): {module name: [changes]} by
    the attach_extra_lora rules (lora.LayerResolver), merged as install_state installs each Linear (install) or, for
    the rest, when the loader returns (apply_pending)."""

    def __init__(self, ctx, model: nn.Module, expert: str | None):
        from .lora import LayerResolver

        self.ctx, self.model, self.expert = ctx, model, expert
        self.files = [f for f in ctx.files if f.expert == "both" or f.expert == expert]
        self.targets: dict[str, list[_Change]] = {}
        self.ok: dict[int, int] = {f.idx: 0 for f in self.files}
        self.missed: dict[int, list[str]] = {f.idx: [] for f in self.files}
        self.layers: dict[int, set[str]] = {f.idx: set() for f in self.files}  # the layers each file changed
        self.requantized = 0
        resolvers: dict[bool, LayerResolver] = {}
        for f in self.files:
            res = resolvers.get(f.kohya)
            if res is None:
                res = resolvers[f.kohya] = LayerResolver(model, ctx.rename, kohya=f.kohya)
            for ch in f.changes:
                target = _resolve(res, ch)
                if target is None:
                    self.missed[f.idx].append(ch.name)
                else:
                    self.targets.setdefault(target, []).append(ch)
        self.pending = set(self.targets)

    def wants(self, name: str) -> bool:
        return name in self.pending

    def merge(self, name: str, w, b):
        """(weight, bias) of layer `name` with its changes merged: weight fp32 (on w's device) when a weight change
        was merged at a strength other than 0, else w as given (None or a QuantWeight included, so nothing is
        quantized again for a change that missed or merges nothing); bias likewise, in its own dtype. w may be a
        QuantWeight (dequantized here when a weight change needs it). A change at strength 0 that fits still counts
        as landing (a file at strength 0 is not "fits no layer")."""
        from . import quant as Q

        self.pending.discard(name)
        changes = self.targets.get(name, [])
        wf = bf = None
        changed = False  # a weight change merged at a strength other than 0
        for ch in changes:
            if ch.param == "bias":
                if b is None or tuple(b.shape) != tuple(ch.tensor.shape):
                    self.missed[ch.file.idx].append(name + " (bias)")
                    continue
                if ch.file.strength != 0:
                    if bf is None:
                        bf = b.detach().to(torch.float32, copy=True)
                    bf.add_(ch.tensor.to(bf.device), alpha=ch.file.strength)
            else:
                if w is None or (isinstance(w, torch.Tensor) and w.device.type == "meta"):
                    self.missed[ch.file.idx].append(name)
                    continue
                if wf is None:
                    wf = (w.dequantize(torch.float32) if isinstance(w, Q.QuantWeight)
                          else w.detach().to(torch.float32, copy=True))
                got = _apply_weight(wf, ch)
                if got is None:
                    self.missed[ch.file.idx].append(name)
                    continue
                wf = got
                changed = changed or ch.file.strength != 0
            self.ok[ch.file.idx] += 1
            self.layers[ch.file.idx].add(name)
            self.ctx.touched.add(id(self.model))
        return (wf if changed else w), (b if bf is None else bf.to(b.dtype))

    def install(self, name: str, w, b, quant: str, dtype, quantize: bool, on_work=None, from_work=None):
        """install_state's hook for one Linear: (w, b) to install, with the changes for `name` merged before any
        quantization. A float weight comes back fp32 when install_state will quantize it (quantize: its own rule for
        this layer), else in its own dtype and place; a weight the file holds quantized is quantized once more, to
        the format install_state would give it (its own under "auto"), or dequantized to `dtype` under "none"."""
        from . import quant as Q

        on_work = on_work or (lambda t: t)
        from_work = from_work or (lambda t: t)
        src = w
        moved = on_work(src)
        w, b = self.merge(name, moved, b)
        if w is moved:  # no weight change merged
            return src, b
        if isinstance(src, Q.QuantWeight):
            target = src.fmt if quant == "auto" else quant
            if target == "none":
                return from_work(w.to(dtype)), b
            return from_work(Q.quantize_weight(w, target, src.group if target == src.fmt else 256)), b
        if quantize:
            return w, b  # install_state quantizes the merged fp32 weight
        return w.to(device=src.device, dtype=src.dtype), b

    def apply_pending(self) -> None:
        """Merge every change no install saw into the model as it is now: float weights in place (fp32 math), a
        quantized layer dequantized, merged and quantized again to its own format."""
        from . import quant as Q

        for name in sorted(self.pending):
            module = self.model.get_submodule(name)
            if isinstance(module, Q.QuantLinear):
                qw = module.qw
                w, b = self.merge(name, qw, module.bias)
                if w is not qw:
                    new = Q.quantize_weight(w.to(module.qdata.device), qw.fmt, qw.group)
                    module.set_weight(new)  # (codes, scales and an nvfp4 stabilizer together)
                    self.requantized += 1
                if b is not None and b is not module.bias:
                    module.bias = b.to(module.bias.device)
                continue
            weight = getattr(module, "weight", None)
            bias = getattr(module, "bias", None)
            weight = weight if isinstance(weight, torch.Tensor) else None
            bias = bias if isinstance(bias, torch.Tensor) else None
            w, b = self.merge(name, weight, bias)
            # new storage, not an in-place copy: the loader's tensors may be shared with what it read them from
            if w is not weight and w is not None:
                weight.data = w.to(weight.device, weight.dtype)
            if b is not bias and b is not None:
                bias.data = b.to(bias.device, bias.dtype)
        self.pending.clear()


def _resolve(res, ch: _Change) -> str | None:
    """The model's module a change lands on (attach_extra_lora's rules), or None. A LoRA / LoKr / LoHa entry also lands
    on an nn.Conv1d or nn.Conv3d of that name (or its rename), which the sampling-only LoRAs do not reach (Wan 2.2's
    patch_embedding, PAN 2's x_embedder); its weight is merged when the loader returns (apply_pending). A kohya
    file's weight or bias offset (diff / w_norm, diff_b / b_norm) whose stem a norm shares with a layer or another
    norm is refused (ValueError) before any target is taken, even when its shape fits the layer."""
    if ch.what != "delta":
        res.kohya_norm(ch.name)  # (raises for an ambiguous stem; a file that is not kohya: nothing)
    kind, target = res.layer(ch.name)
    if kind is not None:
        return target
    if ch.what == "delta":
        name = res.own_name(target)
        return name if isinstance(res.module(name), (nn.Conv1d, nn.Conv3d)) else None
    target, module = res.norm(ch.name)
    if module is None:
        return None
    t = getattr(module, ch.param, None)
    return target if isinstance(t, torch.Tensor) else None


class _Context:
    def __init__(self, arch, files: list[_File], ident: list[dict], strict: bool, what: str):
        self.arch, self.files, self.ident, self.strict, self.what = arch, files, ident, strict, what
        self.rename = getattr(arch, "lora_module_name", None) if arch is not None else None
        self.expert: str | None = None
        self.plans: dict[int, _Plan] = {}
        self.touched: set[int] = set()
        cands = set()
        for f in files:
            for ch in f.changes:
                cands.add(ch.name)
                cands.add(ch.name.replace(".", "_"))
                if self.rename is not None:
                    try:
                        cands.add(self.rename(ch.name))
                    except Exception:  # noqa: BLE001 - a rename that does not take this name
                        pass
        self.candidates = cands

    def plan(self, model: nn.Module, expert: str | None) -> _Plan:
        plan = self.plans.get(id(model))
        if plan is None:
            plan = self.plans[id(model)] = _Plan(self, model, expert)
        return plan


def _top() -> _Context | None:
    stack = getattr(_LOCAL, "stack", None)
    return stack[-1] if stack else None


def install_plan(model: nn.Module) -> _Plan | None:
    """For install_state (and PAN 2's install): the merge plan of the model it fills, None when no merge is open in
    this thread (every load without merge_loras). A model filled in several calls (shard by shard) keeps one plan."""
    ctx = _top()
    if ctx is None:
        return None
    return ctx.plan(model, ctx.expert)


def defers(key: str) -> bool:
    """Whether a weight a loader is about to quantize while it reads (MiniMax H3's stream) may be one a merge changes:
    then it is left in float for install_state to merge and quantize once. Name-only, generous."""
    ctx = _top()
    if ctx is None or not key.endswith(".weight"):
        return False
    module = key[: -len(".weight")]
    return module in ctx.candidates or module.replace(".", "_") in ctx.candidates


def merge_now(model: nn.Module) -> None:
    """For a loader that quantizes after it builds the model (SDXL's UNet): merge the open merge's changes into
    `model` now, while its weights are float (finish then finds nothing left to merge). No merge open: nothing."""
    ctx = _top()
    if ctx is None:
        return
    for root, expert in _roots(model):
        ctx.plan(root, expert if expert is not None else ctx.expert).apply_pending()


@contextlib.contextmanager
def expert_scope(name: str):
    """While the block runs, the merge open in this thread applies the rows for Wan 2.2 A14B's `name` expert ("high"
    / "low") and the "both" rows (wan22.loading.get_experts loads each expert inside one). No merge open: nothing."""
    ctx = _top()
    if ctx is None:
        yield
        return
    prev, ctx.expert = ctx.expert, name
    try:
        yield
    finally:
        ctx.expert = prev


def _roots(model: nn.Module) -> list[tuple[nn.Module, str | None]]:
    """The models a merge lands on: a Wan 2.2 A14B pair's two experts, else the model itself."""
    if callable(getattr(model, "expert", None)) and isinstance(getattr(model, "high", None), nn.Module) \
            and isinstance(getattr(model, "low", None), nn.Module):
        return [(model.high, "high"), (model.low, "low")]
    return [(model, None)]


def warn_once(msg: str) -> None:
    """log.warning once per process (a replica's load repeats its model's warnings)."""
    if msg not in _LOGGED:
        _LOGGED.add(msg)
        log.warning(msg)


def _finish(ctx: _Context, model: nn.Module) -> list[str]:
    """Merge what the install did not, check every file landed, stamp the model; returns the merge's warnings."""
    roots = _roots(model)
    root_ids = {id(m) for m, _ in roots}
    stray = [ctx.plans[i] for i in ctx.touched if i not in root_ids]
    if stray:
        raise RuntimeError(f"merge_loras: a LoRA was merged into a model that is not the {ctx.what} the loader returned "
                           f"({type(stray[0].model).__name__}); nothing is merged into a text encoder or a part of the "
                           "model loaded on its own")
    family = (ctx.arch.label or ctx.arch.name) if ctx.arch is not None else "this model"
    notes = []
    for root, expert in roots:
        plan = ctx.plans.get(id(root)) or ctx.plan(root, expert)
        plan.apply_pending()
        if plan.requantized:
            log.info("merge_loras: %d quantized layers dequantized, merged and quantized again%s", plan.requantized,
                     f" ({expert}-noise expert)" if expert else "")
        where = f"{family}'s {expert}-noise expert" if expert else f"{family} ({ctx.what})"
        for f in plan.files:
            ok, missed = plan.ok[f.idx], sorted(set(plan.missed[f.idx]))
            total = ok + len(plan.missed[f.idx])
            if not ok:
                msg = (f"{_label(f.idx + 1, f.path)}: none of its {total} entries matches a layer of {where} (e.g. "
                       f"{', '.join(missed[:3])}): it is not a LoRA for this model")
                if ctx.strict:
                    raise ValueError(msg)
                notes.append(msg + "; nothing of it is merged")
                continue
            log.info("merge_loras: merged %s at strength %g into %d layers of %s", f.name, f.strength,
                     len(plan.layers[f.idx]), where)
            if missed:
                notes.append(f"{_label(f.idx + 1, f.path)}: {len(missed)} of its {total} entries match no layer of "
                             f"{where} and are not merged (e.g. {', '.join(missed[:3])})")
    for f in ctx.files:
        if f.te:
            notes.append(f"{_label(f.idx + 1, f.path)}: {f.te} text-encoder entries are not merged (only the diffusion "
                         "model is)")
    for n in notes:
        warn_once(n)
    # (stamped only here, after every file of every root passed the fit check: a refused load is never stamped)
    setattr(model, STAMP, [dict(e) for e in ctx.ident])
    setattr(model, NOTES, list(notes))
    return notes


@contextlib.contextmanager
def _opened(ctx: _Context):
    stack = getattr(_LOCAL, "stack", None)
    if stack is None:
        stack = _LOCAL.stack = []
    stack.append(ctx)
    try:
        yield ctx
    finally:
        stack.pop()


def _context(arch, cfg, strict: bool, what: str) -> _Context:
    rs = rows(cfg)
    problems = preflight(cfg, arch)
    errors = [m for level, m in problems if level == "error"]
    if errors:
        raise ValueError("merge_loras: " + "; ".join(errors))
    for level, m in problems:
        if level == "warning" and "text-encoder entries" not in m:  # (finish names those once more)
            warn_once(m)
    files = [_read_file(i, r, arch) for i, r in enumerate(rs)]
    return _Context(arch, files, identity(cfg), strict, what)


def load_merged(arch, cfg, load):
    """Arch.get_transformer's body: load() (the family's _get_transformer) with cfg.merge_loras merged into the model
    it builds, which comes back stamped (require_merged). A file that reaches no layer stops the load (ValueError
    naming it and the model); load() alone when nothing is to be merged."""
    if not rows(cfg):
        return load()
    ctx = _context(arch, cfg, strict=True, what="diffusion model")
    with _opened(ctx):
        model = load()
        _finish(ctx, model)
    return model


def load_sample(arch, cfg, path: str, device, quant: str = "auto", models_dir: str = "models"):
    """The sampling model (sample_model_path, arch.load_any_transformer) with the same merge as the training model,
    by the same rules: a file that reaches none of it stops the load (ValueError naming the file and the sampling
    model; no model comes back, so none is stamped), one that reaches only some of it is a warning."""
    def load():
        model = arch.load_any_transformer(path, device, quant, models_dir)
        check = getattr(arch, "check_sample_model", None)  # (a stand-in arch has none)
        if check is not None:
            check(cfg, path)
        return model

    if not rows(cfg):
        return load()
    ctx = _context(arch, cfg, strict=True, what="sampling model")
    with _opened(ctx):
        model = load()
        _finish(ctx, model)
    return model


def stamp(model) -> list[dict] | None:
    """The identity() a model was loaded with (None: loaded outside a merge)."""
    return getattr(model, STAMP, None)


def notes(model) -> list[str]:
    """The merge's warnings for a loaded model (partial fits, text-encoder entries), for the run status and report."""
    return list(getattr(model, NOTES, None) or [])


def require_merged(model, cfg, what: str = "the model", expect: list[dict] | None = None) -> None:
    """Raise when cfg merges LoRAs and `model` was not loaded with that merge (a loader that went around
    Arch.get_transformer, or a model loaded for another config). expect: the identity to match (the training model's
    stamp, for its replicas and the sampling model: a file replaced since then is a different merge); None reads the
    files now."""
    if not rows(cfg):
        return
    want = identity(cfg) if expect is None else expect
    got = stamp(model)
    if got is None or not same(got, want):
        raise RuntimeError(f"merge_loras: {what} was loaded without the LoRAs this run merges into it ("
                           f"{describe(want)}; it has {describe(got) if got is not None else 'none'}): every "
                           "transformer must come from Arch.get_transformer")
