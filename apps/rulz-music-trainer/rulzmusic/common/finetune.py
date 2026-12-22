# Copied from rulztrainer 4.28.0 apps/RulzTrainer/rulztrainer/finetune.py (MIT, same owner); adapted for RulZ Music Trainer
"""Full fine-tune of a model's own Linear layers by rotating windows, and its extraction into LoRA factors.

Model-agnostic core (M10): no family imports. A family hands the controller its root modules
(`{root_id: nn.Module}`) and an ordered list of root-qualified slots `(root_id, relative_name)`, each an `nn.Linear`
or the copied `QuantLinear` (common/quant.py). The rest is RulZ AI Trainer's design:

* The trunk stays as loaded (bf16, fp32 or int8). Each slot's original weight is kept on the CPU in its own format
  (a dense tensor, or the QuantWeight bytes and scales), and its update as a bf16 *delta* on the CPU, so a frozen
  layer is always rebuilt from the exact original plus its delta and never accumulates re-quantization error. A
  slot whose delta is zero is rebuilt from the original bytes themselves.
* Slots are grouped into *components* (one relative name across every block, per root) and packed into *windows*
  that fit a byte budget. The active window's layers are `TunedLinear`s: fp32 weight Parameters (forward in the
  activations' dtype), frozen bias. Everything else, biases and non-selected parameters included, is frozen.
* The training loop (core/loop.py) owns the optimizer, the LR schedule and the safe step boundaries: it activates a
  window, steps, calls `pull_to_base(lr * anchor)` after each optimizer step and `record_step()`, and rotates
  (deactivate, activate the next window, a fresh optimizer) only between optimizer steps.
* `save_delta` / `load_delta` write and read a versioned, self-describing delta file (family, variant, the caller's
  base + quantization fingerprint, the full target manifest with shapes and formats, the window plan and per-slot
  progress). Loading is strict and fails closed on any mismatch (RulZ AI Trainer skips unknown keys; this does not).
* `extract(ranks)` returns per-slot LoRA factors (down [r, in], up [out, r], alpha = r, so up @ down is the best
  rank-r approximation of the delta); the rank is capped per layer at min(out, in). Factors are format-free: the
  family exporters turn them into files.

Differences from RulZ AI Trainer: root-qualified slot identities, dense layers keep their own dtype (not only bf16),
strict delta files with an identity, progress kept per slot (so a partial cycle is labelled, also across a
continuation), multi-rank extraction from one SVD per layer with a fixed seed, a budget helper that needs a measured
reserve instead of the image-megapixel one, and no LoRALinear wrapper handling (a family enumerates the bare layers
before any adapter is injected; a parametrized layer is refused).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

from . import quant as Q
from .atomic import save_safetensors

# 2: adds targets_fingerprint (a content hash of every target layer's original weights). Version 1 files came only
# from test builds before M10 shipped and are refused.
FORMAT_VERSION = 2
MARKER_KEY = "rulzmusic_finetune"
MARKER_VALUE = "delta"
DELTA_SUFFIX = ".delta"
RESERVED_META = ("rulzmusic_finetune", "format_version", "family", "variant", "base_fingerprint",
                 "targets_fingerprint", "targets", "windows", "progress")
# fp32 weight + grad + optimizer state (+ the bf16 copy of RulZ AI Trainer's estimate); the anchor's original copy on
# the GPU adds ANCHOR_BYTES. Planning figures, not measurements.
BYTES_PER_WEIGHT = {"adafactor": 10, "adamw": 18}
ANCHOR_BYTES = 2
SVD_SEED = 0  # torch.svd_lowrank draws random numbers: a fixed seed (global RNG restored) gives the same factors
QUANT_FLAGS = ("int8_matmul", "int8_backward", "nvfp4_matmul", "nvfp4_backward")

SlotId = tuple[str, str]  # (root_id, relative module name)


class FineTuneError(ValueError):
    """A fine-tune setting, plan or delta file that cannot be used; the message says what to change."""


def slot_key(root: str, name: str) -> str:
    """The slot's identity in plans and files: "<root>:<relative name>"."""
    return f"{root}:{name}"


def split_key(key: str) -> SlotId:
    root, _, name = key.partition(":")
    return root, name


def normalize_device(device) -> torch.device:
    """A torch.device that compares equal to a tensor's own: "cuda" -> "cuda:<current device>", "cpu:0" -> "cpu"."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        try:
            dev = torch.device("cuda", torch.cuda.current_device())
        except Exception:  # noqa: BLE001 - no CUDA here: the comparison below reports the mismatch
            pass
    elif dev.type == "cpu" and dev.index is not None:
        dev = torch.device("cpu")
    return dev


@dataclass(frozen=True)
class DeltaIdentity:
    """What a delta is relative to, supplied by the family: a delta only loads onto the same identity.
    `base_fingerprint` must cover the exact base weights and their quantization (e.g. the checkpoint's hash plus
    "int8" or "bf16")."""
    family: str
    variant: str
    base_fingerprint: str

    def __post_init__(self) -> None:
        for k in ("family", "variant", "base_fingerprint"):
            v = getattr(self, k)
            if not isinstance(v, str) or not v.strip():
                raise FineTuneError(f"DeltaIdentity.{k} must be a non-empty string")


@dataclass(frozen=True)
class LoraFactors:
    """One slot's extracted LoRA: up @ down approximates the delta (alpha = rank, so the scale is 1)."""
    root: str
    name: str
    down: torch.Tensor  # [rank, in]
    up: torch.Tensor  # [out, rank]
    rank: int
    alpha: float

    @property
    def slot(self) -> SlotId:
        return (self.root, self.name)


class TunedLinear(nn.Module):
    """A Linear being fine-tuned: fp32 weight Parameter, the forward in the activations' dtype, the original bias
    (frozen, the same tensor). state_dict keys are a Linear's ("weight", "bias")."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone().float().contiguous())  # its own storage, never the base's
        if bias is not None:
            self.register_buffer("bias", bias.detach())
        else:
            self.bias = None
        self.out_features, self.in_features = self.weight.shape
        self.compute_dtype = compute_dtype  # the trunk layer's (quant.linear_compute_dtype reads it), not fp32

    def forward(self, x):
        return nn.functional.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, fine-tuned (fp32)"


@dataclass
class Slot:
    """One fine-tuned Linear: where it sits, its frozen original (on the CPU) and its delta."""
    root: str
    name: str
    key: str
    comp: str  # component key: root plus the name with its block index wildcarded (decoder:layers.*.attn.q_proj)
    block: int | None
    numel: int
    shape: tuple[int, int]  # (out, in)
    fmt: str  # "dense" (an nn.Linear in its own dtype) or a QuantWeight format (int8, int8_convrot, nvfp4)
    base: Any  # dense: CPU tensor in the layer's dtype; quantized: QuantWeight on the CPU (the original bytes)
    dtype: torch.dtype  # dense: the weight's dtype; quantized: the QuantLinear's compute dtype
    device: torch.device  # where the layer lives
    bias: torch.Tensor | None  # the original bias tensor (kept as it is)
    flags: dict = field(default_factory=dict)  # a QuantLinear's matmul settings, put back on re-quantization
    delta: torch.Tensor | None = None  # bf16 CPU [out, in]; None = zero
    live: TunedLinear | None = None  # while its window trains
    anchor: Any = None  # its original weight on the device (own format) while its window trains
    steps: int = 0  # optimizer steps this slot has trained (continued deltas included)


def component_key(name: str) -> tuple[str, int | None]:
    """("layers.*.proj.q", 7) for "layers.7.proj.q"; a name without a block index is its own component."""
    m = re.search(r"(?:^|\.)(\d+)(?:\.|$)", name)
    if not m:
        return name, None
    head = name[: m.start(1)]
    tail = name[m.end(1):]
    return f"{head}*{tail}", int(m.group(1))


def plan_windows(slots: Sequence[Slot], budget: int, bytes_per_weight: int) -> list[list[str]]:
    """The windows: lists of slot keys. Components in model order are packed into the fewest windows whose weights
    (bytes_per_weight each) fit `budget` bytes; a component larger than the budget is cut into block ranges. Raises
    FineTuneError when a single layer cannot fit."""
    if bytes_per_weight <= 0:
        raise FineTuneError("bytes_per_weight must be positive")
    comps: dict[str, list[Slot]] = {}
    for s in slots:
        comps.setdefault(s.comp, []).append(s)
    windows: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for group in comps.values():
        group = sorted(group, key=lambda s: (s.block if s.block is not None else -1, s.key))
        size = sum(s.numel for s in group) * bytes_per_weight
        if size <= budget:
            if cur and cur_bytes + size > budget:
                windows.append(cur)
                cur, cur_bytes = [], 0
            cur += [s.key for s in group]
            cur_bytes += size
            continue
        if cur:
            windows.append(cur)
            cur, cur_bytes = [], 0
        chunk: list[str] = []
        chunk_bytes = 0
        for s in group:  # cut the component into block ranges that fit
            one = s.numel * bytes_per_weight
            if one > budget:
                raise FineTuneError(_too_big(s.key, one, budget))
            if chunk and chunk_bytes + one > budget:
                windows.append(chunk)
                chunk, chunk_bytes = [], 0
            chunk.append(s.key)
            chunk_bytes += one
        if chunk:
            windows.append(chunk)
    if cur:
        windows.append(cur)
    return windows


def _too_big(what: str, need: int, budget: int) -> str:
    return (f"{what} alone needs {need / 2**30:.2f} GiB in a fine-tune window, more than the {max(budget, 0) / 2**30:.2f}"
            " GiB a window may use: free GPU memory (shorter audio buckets, a smaller batch, an int8 base), use "
            "adafactor instead of adamw, set finetune.window_gb by hand, or leave this target out of the fine-tune")


def describe_window(keys: Sequence[str]) -> str:
    """"decoder:layers.*.q_proj (24 blocks)" / "decoder:layers.*.o_proj blocks 11-21" for a window's slot keys."""
    comps: dict[str, list[int | None]] = {}
    for k in keys:
        root, name = split_key(k)
        c, b = component_key(name)
        comps.setdefault(f"{root}:{c}", []).append(b)
    parts = []
    for c, blocks in comps.items():
        bs = [b for b in blocks if b is not None]
        if not bs:
            parts.append(c)
        elif len(bs) == 1:
            parts.append(f"{c} block {bs[0]}")
        else:
            parts.append(f"{c} blocks {min(bs)}-{max(bs)}" + (f" ({len(bs)})" if max(bs) - min(bs) + 1 != len(bs)
                                                               else ""))
    return "; ".join(parts)


# ------------------------------------------------------------------ memory budget
def bytes_per_weight(optimizer: str = "adafactor", anchored: bool = True) -> int:
    """Planned GPU bytes per trained weight in a window: 12 with Adafactor + anchor, 20 with AdamW + anchor."""
    name = str(optimizer).lower()
    if name not in BYTES_PER_WEIGHT:
        raise FineTuneError(f"unknown fine-tune optimizer {optimizer!r} (one of {', '.join(BYTES_PER_WEIGHT)})")
    return BYTES_PER_WEIGHT[name] + (ANCHOR_BYTES if anchored else 0)


def window_budget(free_bytes: int, *, reserve_bytes: int, largest_layer_numel: int, bytes_per_weight: int,
                  window_gb: float = 0.0) -> int:
    """Bytes one window may hold. `window_gb` > 0 is the user's own size. Otherwise (auto) the largest window that
    fits: GPU memory free after the model and cache are loaded (`free_bytes`, measured) less `reserve_bytes`, the
    measured room for activations, renders and fragmentation (it must be positive: an auto window with no reserve
    would leave nothing for the forward pass). Raises FineTuneError with advice when one layer cannot fit."""
    if window_gb and window_gb > 0:
        budget = int(float(window_gb) * 2**30)
    else:
        if reserve_bytes is None or reserve_bytes <= 0:
            raise FineTuneError("an automatic fine-tune window needs a measured reserve for activations and renders "
                                "(finetune.reserve_gb > 0, or the family's measurement); or set finetune.window_gb")
        budget = int(free_bytes) - int(reserve_bytes)
        if budget <= 0:
            raise FineTuneError(f"no GPU memory is left for a fine-tune window: {free_bytes / 2**30:.2f} GiB free, "
                                f"{reserve_bytes / 2**30:.2f} GiB kept for activations and renders. Free GPU memory "
                                "(an int8 base, shorter audio buckets, a smaller batch) or lower finetune.reserve_gb")
    need = int(largest_layer_numel) * int(bytes_per_weight)
    if need > budget:
        raise FineTuneError(_too_big("the largest target layer", need, budget))
    return budget


# ------------------------------------------------------------------ extraction
def _svd_top(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(u [m, r], s [r], vh [r, n]) of the delta's top r singular triplets; exact for small or full-rank requests, a
    seeded randomized SVD otherwise (the global RNG is left as it was)."""
    m, n = delta.shape
    r = max(1, min(int(rank), m, n))
    d = delta.float()
    if min(m, n) <= 512 or r >= min(m, n):
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        return u[:, :r], s[:r], vh[:r]
    # torch.manual_seed reseeds the CPU generator and every CUDA device's, whatever device d is on: all of them are
    # put back afterwards (torch.random.fork_rng would only restore the devices it is given).
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(SVD_SEED)
        u, s, v = torch.svd_lowrank(d, q=min(r + 8, min(m, n)), niter=4)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return u[:, :r], s[:r], v[:, :r].T


def lowrank_factors(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [r, in], up [out, r]) with up @ down the best rank-r approximation of delta (the singular values split
    evenly between the two); r = min(rank, out, in). CPU fp32 tensors."""
    u, s, vh = _svd_top(delta, rank)
    sq = torch.sqrt(s)
    return (sq[:, None] * vh).contiguous().cpu(), (u * sq[None, :]).contiguous().cpu()


def _check_ranks(ranks: Iterable[int]) -> list[int]:
    out = [int(r) for r in ranks]
    if not out or any(r < 1 for r in out) or len(set(out)) != len(out):
        raise FineTuneError(f"extract ranks must be distinct positive integers, not {list(ranks)!r}")
    return out


def _add_factors(out: dict[int, dict[SlotId, LoraFactors]], root: str, name: str, delta: torch.Tensor,
                 ranks: list[int], device, min_norm: float) -> None:
    """One layer's factors into `out` (nothing when its delta is below `min_norm`). Only this layer's fp32 delta and
    SVD workspace live on `device`, freed before returning; the factors go to the CPU."""
    d = delta.to(device or delta.device, torch.float32)
    del delta  # the caller's reference is the only other one: the source copy goes as soon as the caller lets go
    if float(d.norm()) < min_norm:
        return
    u, s, vh = _svd_top(d, max(ranks))
    del d
    sq = torch.sqrt(s)
    down_all, up_all = (sq[:, None] * vh).cpu(), (u * sq[None, :]).cpu()
    del u, s, vh, sq
    for r in ranks:
        k = min(r, down_all.shape[0])
        out[r][(root, name)] = LoraFactors(root, name, down_all[:k].contiguous(), up_all[:, :k].contiguous(),
                                           k, float(k))


def extract_factors(deltas: Mapping[SlotId, torch.Tensor], ranks: Iterable[int], *, device=None,
                    min_norm: float = 1e-6) -> dict[int, dict[SlotId, LoraFactors]]:
    """{rank: {(root, name): LoraFactors}} for every delta whose norm reaches `min_norm` (untouched layers are left
    out). One SVD per layer at the largest rank, sliced for the others; one layer at a time on `device` (default:
    where each delta is)."""
    ranks = _check_ranks(ranks)
    out: dict[int, dict[SlotId, LoraFactors]] = {r: {} for r in ranks}
    for (root, name), d in deltas.items():
        _add_factors(out, root, name, d, ranks, device, min_norm)
    return out


# ------------------------------------------------------------------ delta files
@dataclass
class DeltaFile:
    """A delta file's validated contents. `targets` is {slot key: ((out, in), fmt)} in plan order."""
    identity: DeltaIdentity
    targets: dict[str, tuple[tuple[int, int], str]]
    windows: list[list[str]]
    progress: dict
    deltas: dict[SlotId, torch.Tensor]  # bf16 CPU; only the slots that moved
    metadata: dict[str, str]  # everything else the writer put in (strings)
    targets_fingerprint: str = ""  # content hash of the targets' original weights (FineTuneController.targets_fingerprint)


def read_delta_metadata(path) -> dict[str, str]:
    from safetensors import safe_open

    with safe_open(str(path), "pt") as f:
        return dict(f.metadata() or {})


def load_delta_file(path) -> DeltaFile:
    """Read and validate a delta file on its own (no model): marker, format version, identity, manifest, and that
    every tensor is a listed target with the listed shape. Raises FineTuneError, never skips."""
    from safetensors.torch import load_file

    path = Path(path)
    if not path.is_file():
        raise FineTuneError(f"{path}: no such fine-tune delta file")
    try:
        meta = read_delta_metadata(path)
    except Exception as e:  # noqa: BLE001 - a damaged or foreign file
        raise FineTuneError(f"{path}: not a readable safetensors file ({e})") from e
    if meta.get(MARKER_KEY) != MARKER_VALUE:
        raise FineTuneError(f"{path}: not a RulZ Music Trainer fine-tune delta file")
    if meta.get("format_version") == "1":
        raise FineTuneError(f"{path}: delta format version 1 (a test build before M10 shipped): it has no "
                            "targets_fingerprint and cannot be checked against the base weights; train it again")
    if meta.get("format_version") != str(FORMAT_VERSION):
        raise FineTuneError(f"{path}: delta format version {meta.get('format_version')!r}, this version reads "
                            f"{FORMAT_VERSION}")
    fingerprint = meta.get("targets_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise FineTuneError(f"{path}: damaged fine-tune metadata (no targets_fingerprint)")
    try:
        identity = DeltaIdentity(meta["family"], meta["variant"], meta["base_fingerprint"])
        targets_raw = json.loads(meta["targets"])
        windows = json.loads(meta.get("windows", "[]"))
        progress = json.loads(meta.get("progress", "{}"))
        targets = {slot_key(t[0], t[1]): ((int(t[2][0]), int(t[2][1])), str(t[3])) for t in targets_raw}
    except (KeyError, ValueError, TypeError, IndexError) as e:
        raise FineTuneError(f"{path}: damaged fine-tune metadata ({e})") from e
    if len(targets) != len(targets_raw):
        raise FineTuneError(f"{path}: the target list names a layer twice")
    state = load_file(str(path))
    deltas: dict[SlotId, torch.Tensor] = {}
    for tkey, t in state.items():
        if not tkey.endswith(DELTA_SUFFIX):
            raise FineTuneError(f"{path}: unexpected tensor {tkey!r}")
        key = tkey[: -len(DELTA_SUFFIX)]
        if key not in targets:
            raise FineTuneError(f"{path}: tensor {tkey!r} is not in the file's target list")
        if tuple(t.shape) != targets[key][0]:
            raise FineTuneError(f"{path}: {key} has shape {tuple(t.shape)}, the target list says {targets[key][0]}")
        deltas[split_key(key)] = t
    extra = {k: v for k, v in meta.items() if k not in RESERVED_META}
    return DeltaFile(identity, targets, windows, progress, deltas, extra, fingerprint)


def extract_delta_file(path, ranks: Iterable[int], *, device="cpu",
                       min_norm: float = 1e-6) -> tuple[DeltaFile, dict[int, dict[SlotId, LoraFactors]]]:
    """Extract LoRA factors from a saved delta file without the model (for the CLI and the WebUI's offline action)."""
    df = load_delta_file(path)
    factors = extract_factors(df.deltas, ranks, device=device, min_norm=min_norm)
    if not any(factors.values()):
        raise FineTuneError(f"{path}: no layer moved; nothing to extract")
    return df, factors


# ------------------------------------------------------------------ the controller
class FineTuneController:
    """The fine-tune of one model: its slots, the window plan, the active window, deltas, files and extraction.

    `roots`: {root_id: module}; `slots`: ordered (root_id, relative_name) pairs, each an nn.Linear or QuantLinear
    inside that root; `identity`: what the deltas are relative to; `device`: where windows train (default: the
    first slot's device; every slot must live there). Every parameter of every root is frozen here."""

    def __init__(self, roots: Mapping[str, nn.Module], slots: Sequence[SlotId], *, identity: DeltaIdentity,
                 device=None, anchor: float = 0.0):
        if not roots:
            raise FineTuneError("no root modules to fine-tune")
        for rid in roots:
            if not isinstance(rid, str) or not rid or ":" in rid:
                raise FineTuneError(f"root id {rid!r} must be a non-empty string without ':'")
        if not slots:
            raise FineTuneError("no target layers selected for the fine-tune")
        if not isinstance(identity, DeltaIdentity):
            raise FineTuneError("identity must be a DeltaIdentity")
        if not math.isfinite(anchor) or anchor < 0:
            raise FineTuneError("anchor must be a finite number >= 0")
        self.roots = dict(roots)
        self.identity = identity
        self.anchor = float(anchor)
        self.slots: dict[str, Slot] = {}
        seen_modules: dict[int, str] = {}
        for item in slots:
            root, name = item
            key = slot_key(root, name)
            if key in self.slots:
                raise FineTuneError(f"target {key} is listed twice")
            if root not in self.roots:
                raise FineTuneError(f"target {key}: unknown root {root!r}")
            if not isinstance(name, str) or not name.strip():
                raise FineTuneError(f"target {key}: an empty layer name is the root module itself; name a layer "
                                    "inside it")
            try:
                mod = self.roots[root].get_submodule(name)
            except AttributeError as e:
                raise FineTuneError(f"target {key}: no such module ({e})") from e
            if mod is self.roots[root]:
                raise FineTuneError(f"target {key} is the root module itself; name a layer inside it")
            if id(mod) in seen_modules:
                raise FineTuneError(f"targets {seen_modules[id(mod)]} and {key} are the same layer")
            seen_modules[id(mod)] = key
            self.slots[key] = self._make_slot(root, name, key, mod)
        devs = {normalize_device(s.device) for s in self.slots.values()}
        self.device = normalize_device(device if device is not None else next(iter(self.slots.values())).device)
        if devs != {self.device}:
            raise FineTuneError(f"every target layer must be on {self.device}; found {sorted(map(str, devs))}")
        for net in self.roots.values():
            for p in net.parameters():
                p.requires_grad_(False)
        self.windows: list[list[str]] = []
        self.active: int | None = None
        self.continued_from: str | None = None
        self.rotations = 0  # optimizer resets after the first window (each rotation starts a fresh optimizer)
        self._targets_fingerprint: str | None = None  # computed on first use (it reads every original weight)

    @staticmethod
    def _make_slot(root: str, name: str, key: str, mod: nn.Module) -> Slot:
        from torch.nn.utils import parametrize

        comp, block = component_key(name)
        comp = f"{root}:{comp}"
        if parametrize.is_parametrized(mod):
            raise FineTuneError(f"target {key} has a weight parametrization (an adapter?): select the bare layers "
                                "before any adapter is injected")
        if isinstance(mod, Q.QuantLinear):
            qw = mod.qw
            base = Q.QuantWeight(qw.fmt, qw.qdata.detach().to("cpu", copy=True),
                                 qw.scale.detach().to("cpu", copy=True),
                                 None if qw.scale2 is None else qw.scale2.detach().to("cpu", copy=True),
                                 tuple(qw.orig_shape), qw.group)
            flags = {k: getattr(mod, k) for k in QUANT_FLAGS if hasattr(mod, k)}
            shape = tuple(int(x) for x in qw.orig_shape)
            return Slot(root, name, key, comp, block, shape[0] * shape[1], shape, qw.fmt, base, mod.compute_dtype,
                        mod.qdata.device, getattr(mod, "bias", None), flags)
        if type(mod) is nn.Linear:
            w = mod.weight
            shape = tuple(int(x) for x in w.shape)
            return Slot(root, name, key, comp, block, shape[0] * shape[1], shape, "dense",
                        w.detach().to("cpu", copy=True), w.dtype, w.device, mod.bias, {})
        raise FineTuneError(f"target {key}: cannot fine-tune a {type(mod).__name__} (only nn.Linear and QuantLinear; "
                            "select the layers before any adapter is injected)")

    # ------------------------------------------------------------ sizes and planning
    @property
    def n_params(self) -> int:
        return sum(s.numel for s in self.slots.values())

    @property
    def largest_layer_numel(self) -> int:
        return max(s.numel for s in self.slots.values())

    def slot_ids(self) -> list[SlotId]:
        return [(s.root, s.name) for s in self.slots.values()]

    @property
    def targets_fingerprint(self) -> str:
        """"blake2b:<hex>" over every target's ORIGINAL weight in slot order: its key, format, shape, dtype and bytes
        (a dense tensor's, or the quantized data and scales). Read from the CPU copies taken when the controller was
        built, so loaded deltas and training never change it. A delta file only loads onto the same value."""
        if self._targets_fingerprint is None:
            h = hashlib.blake2b(digest_size=32)
            for s in self.slots.values():
                h.update(json.dumps([s.key, s.fmt, list(s.shape)]).encode("utf-8"))
                parts = [s.base] if s.fmt == "dense" else [s.base.qdata, s.base.scale, s.base.scale2]
                for t in parts:
                    if t is None:
                        h.update(b"none")
                        continue
                    h.update(f"{t.dtype}{tuple(t.shape)}".encode("utf-8"))
                    if t.numel():
                        h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().data)
            self._targets_fingerprint = "blake2b:" + h.hexdigest()
        return self._targets_fingerprint

    def plan(self, budget_bytes: int, bytes_per_weight: int) -> list[list[str]]:
        """Pack the slots into windows of at most `budget_bytes` (see window_budget). Only between windows."""
        if self.active is not None:
            raise RuntimeError("plan the windows before any window is active")
        self.windows = plan_windows(list(self.slots.values()), int(budget_bytes), int(bytes_per_weight))
        return self.windows

    def window_params(self, i: int) -> int:
        return sum(self.slots[k].numel for k in self.windows[i])

    def describe(self, i: int) -> str:
        return describe_window(self.windows[i])

    # ------------------------------------------------------------ the base and the delta of a slot
    def base_weight(self, slot: Slot, device=None, dtype=torch.float32) -> torch.Tensor:
        dev = device or self.device
        if slot.fmt == "dense":
            return slot.base.to(dev, dtype, copy=True)
        qw = slot.base
        qw = Q.QuantWeight(qw.fmt, qw.qdata.to(dev), qw.scale.to(dev), None if qw.scale2 is None else
                           qw.scale2.to(dev), qw.orig_shape, qw.group)
        return qw.dequantize(torch.float32).to(dtype)

    def delta_of(self, slot: Slot, device=None) -> torch.Tensor:
        """The slot's update as fp32 on `device` (the live weights against the original while its window trains)."""
        dev = device or self.device
        if slot.live is not None:
            return slot.live.weight.detach().to(dev, torch.float32) - self.base_weight(slot, dev)
        if slot.delta is None:
            return torch.zeros(slot.shape, device=dev, dtype=torch.float32)
        return slot.delta.to(dev, torch.float32)

    def _module(self, slot: Slot) -> nn.Module:
        return self.roots[slot.root].get_submodule(slot.name)

    def _set_module(self, slot: Slot, new: nn.Module) -> None:
        old = self._module(slot)
        new.train(old.training)
        parent_name, _, child = slot.name.rpartition(".")
        parent = self.roots[slot.root].get_submodule(parent_name) if parent_name else self.roots[slot.root]
        setattr(parent, child, new)

    @torch.no_grad()
    def _frozen_module(self, slot: Slot) -> nn.Module:
        """The trunk's layer for a slot that is not training: the original, or original + delta in its format."""
        dev = slot.device
        if slot.fmt == "dense":
            if slot.delta is None:
                w = slot.base.to(dev, slot.dtype, copy=True)
            else:
                w = (self.base_weight(slot, dev) + slot.delta.to(dev, torch.float32)).to(slot.dtype)
            lin = nn.Linear(slot.shape[1], slot.shape[0], bias=False, device="meta")
            lin.weight = nn.Parameter(w, requires_grad=False)
            if slot.bias is not None:
                lin.bias = slot.bias if isinstance(slot.bias, nn.Parameter) else nn.Parameter(slot.bias,
                                                                                            requires_grad=False)
            return lin
        if slot.delta is None:  # the original bytes, exactly
            b = slot.base
            qw = Q.QuantWeight(b.fmt, b.qdata.to(dev, copy=True), b.scale.to(dev, copy=True),
                               None if b.scale2 is None else b.scale2.to(dev, copy=True), b.orig_shape, b.group)
        else:  # re-quantized from the same original + delta: never from a previous re-quantization
            merged = self.base_weight(slot, dev) + slot.delta.to(dev, torch.float32)
            qw = Q.quantize_weight(merged, slot.fmt, slot.base.group)
            del merged
        ql = Q.QuantLinear(qw, slot.bias, slot.dtype)  # the bias is already in the compute dtype: the same tensor
        for k, v in slot.flags.items():
            setattr(ql, k, v)
        for bname, buf in list(ql.named_buffers(recurse=False)):  # QuantLinear makes an empty scale2 on the CPU
            if buf is not None and buf.device != dev:
                setattr(ql, bname, buf.to(dev))
        return ql

    # ------------------------------------------------------------ windows in and out
    @torch.no_grad()
    def activate(self, i: int) -> list[nn.Parameter]:
        """Swap window i up to fp32 Parameters (original + delta); returns them, in plan order. All or nothing: if
        any layer fails (out of memory, say) every layer already swapped gets its own frozen module object back, the
        live and anchor copies are dropped, no window is active, and the error is raised."""
        if self.active is not None:
            raise RuntimeError("a window is already active")
        if not self.windows:
            raise RuntimeError("plan the windows first")
        if not 0 <= i < len(self.windows):
            raise IndexError(f"window {i} of {len(self.windows)}")
        params = []
        swapped: list[tuple[Slot, nn.Module]] = []  # (slot, its frozen module), in swap order
        current: Slot | None = None
        try:
            for key in self.windows[i]:
                slot = current = self.slots[key]
                w = self.base_weight(slot)
                if slot.delta is not None:
                    w += slot.delta.to(self.device, torch.float32)
                slot.live = TunedLinear(w, slot.bias, slot.dtype)
                del w
                if self.anchor > 0:
                    slot.anchor = self._original_on_device(slot)
                old = self._module(slot)
                self._set_module(slot, slot.live)
                swapped.append((slot, old))
                params.append(slot.live.weight)
        except BaseException:
            params.clear()
            for slot, old in reversed(swapped):
                self._set_module(slot, old)
                slot.live = slot.anchor = None
            if current is not None:
                current.live = current.anchor = None
            swapped.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            raise
        self.active = i
        return params

    @torch.no_grad()
    def _delta_cpu(self, slot: Slot, *, device_first: bool = False) -> torch.Tensor:
        """A slot's update as fp32 on the CPU: the live weights less the original while its window trains (computed
        on the controller's device when `device_first`, falling back to the CPU if that fails), else its delta."""
        if slot.live is None:
            if slot.delta is None:
                return torch.zeros(slot.shape, dtype=torch.float32)
            return slot.delta.to("cpu", torch.float32)
        if device_first and self.device.type != "cpu":
            try:
                return (slot.live.weight.detach().float() - self.base_weight(slot)).cpu()
            except Exception:  # noqa: BLE001 - e.g. out of memory: the CPU has room
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        return slot.live.weight.detach().to("cpu", torch.float32) - self.base_weight(slot, "cpu")

    @torch.no_grad()
    def deactivate(self, *, on_device: bool = True) -> None:
        """Write the active window back: each delta to the CPU (bf16), the trunk rebuilt from original + delta.

        Two phases: first every live layer's delta is stored on the CPU (on the device when `on_device` and there is
        room, else on the CPU), so the update is safe before any module changes; then each layer's frozen module is
        built. A layer whose frozen module cannot be built keeps its live TunedLinear (its delta already stored); the
        window then stays active and the first such error is raised (deactivate may be called again)."""
        if self.active is None:
            return
        live = [self.slots[k] for k in self.windows[self.active] if self.slots[k].live is not None]
        for slot in live:
            d = self._delta_cpu(slot, device_first=on_device).to(torch.bfloat16)
            slot.delta = d if bool(d.any()) else None
            del d
        failed: list[BaseException] = []
        for slot in live:
            try:
                frozen = self._frozen_module(slot)
                self._set_module(slot, frozen)
            except Exception as e:  # noqa: BLE001 - kept live; reported after the other layers are written back
                failed.append(e)
                continue
            slot.live = slot.anchor = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if failed:
            raise RuntimeError(f"fine-tune: {len(failed)} layer(s) of window {self.active} could not be written back "
                               f"(their deltas are kept): {failed[0]}") from failed[0]
        self.active = None

    def rotate(self) -> list[nn.Parameter]:
        """Deactivate the active window and activate the next one (cyclic); the caller drops its optimizer first. If
        the next window cannot come up, the model is left with no window active (see activate)."""
        if self.active is None:
            raise RuntimeError("no window is active")
        nxt = (self.active + 1) % len(self.windows)
        self.deactivate()
        params = self.activate(nxt)
        self.rotations += 1
        return params

    def _original_on_device(self, slot: Slot):
        if slot.fmt == "dense":
            return slot.base.to(self.device)
        b = slot.base
        return Q.QuantWeight(b.fmt, b.qdata.to(self.device), b.scale.to(self.device),
                             None if b.scale2 is None else b.scale2.to(self.device), b.orig_shape, b.group)

    @torch.no_grad()
    def pull_to_base(self, rate: float) -> None:
        """Decoupled decay toward the original weights for the active window: w -= rate * (w - original), rate =
        lr x anchor. An untrained weight stays exactly where it is."""
        if self.active is None or rate <= 0:
            return
        for key in self.windows[self.active]:
            slot = self.slots[key]
            if slot.live is None or slot.anchor is None:
                continue
            base = slot.anchor.float() if slot.fmt == "dense" else slot.anchor.dequantize(torch.float32)
            w = slot.live.weight
            w.sub_(w.sub(base).mul_(rate))
            del base

    def record_step(self) -> None:
        """One optimizer step done on the active window (the loop calls it after each step)."""
        if self.active is None:
            return
        for key in self.windows[self.active]:
            self.slots[key].steps += 1

    # ------------------------------------------------------------ progress
    @property
    def coverage_even(self) -> bool:
        """True when every slot has trained the same number of steps (a complete cycle, or a single window)."""
        return len({s.steps for s in self.slots.values()}) <= 1

    def progress(self) -> dict:
        """JSON-able progress: windows, active window, steps per window and per slot, whether coverage is even."""
        per_window = [[self.slots[k].steps for k in w] for w in self.windows]
        return {
            "windows": len(self.windows),
            "active": self.active,
            "window_steps": [min(w) if w else 0 for w in per_window],
            "slot_steps": {k: s.steps for k, s in self.slots.items()},
            "complete": self.coverage_even,
            "rotations": self.rotations,
            "continued_from": self.continued_from,
        }

    # ------------------------------------------------------------ files
    def manifest(self) -> list[list]:
        return [[s.root, s.name, list(s.shape), s.fmt] for s in self.slots.values()]

    def save_delta(self, path, metadata: Mapping[str, Any] | None = None) -> Path:
        """Every moved slot's bf16 delta (the active window's live weights included), keyed "<root>:<name>.delta",
        with the identity, the full target manifest, the plan and the progress. Written atomically."""
        extra = dict(metadata or {})
        clash = sorted(set(extra) & set(RESERVED_META))
        if clash:
            raise FineTuneError(f"metadata keys {clash} are reserved for the delta format")
        state = {}
        for key, slot in self.slots.items():
            if slot.live is not None:  # on the CPU: a save (also after an out-of-memory error) needs no GPU memory
                d = self._delta_cpu(slot).to(torch.bfloat16)
            else:
                d = slot.delta
            if d is None or not bool(d.any()):
                continue
            state[key + DELTA_SUFFIX] = d.contiguous()
        meta = {MARKER_KEY: MARKER_VALUE, "format_version": str(FORMAT_VERSION),
                "family": self.identity.family, "variant": self.identity.variant,
                "base_fingerprint": self.identity.base_fingerprint, "targets_fingerprint": self.targets_fingerprint,
                "targets": json.dumps(self.manifest()), "windows": json.dumps(self.windows),
                "progress": json.dumps(self.progress())}
        meta.update({k: (v if isinstance(v, str) else json.dumps(v)) for k, v in extra.items()})
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_safetensors(state, path, metadata=meta)
        return path

    def load_delta(self, path) -> int:
        """Continue from a delta file of the same identity and targets: each slot's delta and step count, the trunk
        rebuilt with them. Not an exact resume (no optimizer state, schedule or RNG). Raises FineTuneError on any
        mismatch, before anything changes. Returns the number of layers that have a delta."""
        if self.active is not None:
            raise RuntimeError("load a delta before any window is active")
        df = load_delta_file(path)
        problems = []
        for k in ("family", "variant", "base_fingerprint"):
            if getattr(df.identity, k) != getattr(self.identity, k):
                problems.append(f"{k} {getattr(df.identity, k)!r} (this run: {getattr(self.identity, k)!r})")
        mine = {s.key: (s.shape, s.fmt) for s in self.slots.values()}
        missing = sorted(set(mine) - set(df.targets))
        extra = sorted(set(df.targets) - set(mine))
        if missing:
            problems.append(f"targets missing from the file: {missing[:3]}{' ...' if len(missing) > 3 else ''}")
        if extra:
            problems.append(f"targets this run does not have: {extra[:3]}{' ...' if len(extra) > 3 else ''}")
        wrong = [f"{k} {df.targets[k]} vs {mine[k]}" for k in mine if k in df.targets and df.targets[k] != mine[k]]
        if wrong:
            problems.append(f"shape or format differs: {wrong[:3]}{' ...' if len(wrong) > 3 else ''}")
        if not missing and not extra and not wrong and df.targets_fingerprint != self.targets_fingerprint:
            problems.append(f"targets_fingerprint {df.targets_fingerprint!r} (this run: {self.targets_fingerprint!r}): "
                            "the original weights of the target layers differ")
        steps = self._checked_slot_steps(df.progress, mine, problems)
        if problems:
            raise FineTuneError(f"{path} does not fit this fine-tune: " + "; ".join(problems))
        new = {}  # everything prepared before the first change; copies, as the file's own tensors keep it mapped and
        # Windows then refuses to replace it at the save
        for key, slot in self.slots.items():
            d = df.deltas.get((slot.root, slot.name))
            new[key] = None if d is None or not bool(d.any()) else d.to("cpu", torch.bfloat16, copy=True).contiguous()
        n = 0
        with torch.no_grad():
            for key, slot in self.slots.items():
                slot.delta = new[key]
                slot.steps = steps.get(key, 0)
                self._set_module(slot, self._frozen_module(slot))
                n += slot.delta is not None
        self.continued_from = str(path)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return n

    @staticmethod
    def _checked_slot_steps(progress: Any, mine: Mapping[str, Any], problems: list[str]) -> dict[str, int]:
        """The file's per-slot step counts, validated (a dict of this run's slot keys to whole numbers >= 0); a
        problem is added to `problems` for anything damaged."""
        if not isinstance(progress, dict):
            problems.append(f"damaged progress (a {type(progress).__name__}, not an object)")
            return {}
        steps = progress.get("slot_steps", {})
        if not isinstance(steps, dict):
            problems.append(f"damaged progress (slot_steps is a {type(steps).__name__}, not an object)")
            return {}
        bad = [f"{k}={v!r}" for k, v in steps.items()
               if k not in mine or isinstance(v, bool) or not isinstance(v, int) or v < 0]
        if bad:
            problems.append(f"damaged progress (slot_steps: {bad[:3]}{' ...' if len(bad) > 3 else ''}; each must be "
                            "a target of this run with a whole number >= 0)")
            return {}
        return {k: int(v) for k, v in steps.items()}

    def extract(self, ranks: Iterable[int], *, device="cpu",
                min_norm: float = 1e-6) -> dict[int, dict[SlotId, LoraFactors]]:
        """{rank: {(root, name): LoraFactors}} of the current deltas (the active window's live weights included);
        untouched layers are left out, each rank is capped at min(out, in) per layer. One layer at a time: its delta
        is formed on the CPU, its SVD runs on `device` (default the CPU, as extract_delta_file, so the factors do not
        depend on free GPU memory) and it is freed before the next layer, so the peak is one layer's fp32 delta plus
        the SVD's workspace."""
        ranks = _check_ranks(ranks)
        out: dict[int, dict[SlotId, LoraFactors]] = {r: {} for r in ranks}
        for slot in self.slots.values():
            if slot.delta is None and slot.live is None:
                continue
            _add_factors(out, slot.root, slot.name, self._delta_cpu(slot), ranks, device, min_norm)
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        return out
