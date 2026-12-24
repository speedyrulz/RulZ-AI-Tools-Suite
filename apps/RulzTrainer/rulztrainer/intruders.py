"""Intruder-dimension reduction: find the "intruder dimensions" a finished LoRA put into a layer, turn them down by a
factor lambda, and save the exact result as a new plain LoRA next to the input.

Detection ported from PEFT (Apache-2.0, Copyright 2025-present the HuggingFace Inc. team): reduce_intruder_dimension in
peft/tuners/lora/intruders.py (v0.22.0), after "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (Shuttleworth et
al., https://huggingface.co/papers/2410.21228).

What an intruder dimension is: take a layer's weight W and its merged weight W + dW (dW = the LoRA's change, up @ down x
scale). The singular vectors of W are the directions the base model uses; fine-tuning with full weights mostly nudges
them, but a LoRA tends to add whole new high-rank directions (singular vectors of W + dW whose largest cosine to every
singular vector of W is low: below `threshold`) among its top `top_k`. The paper ties these to "forgetting": the model
drifts away from what it knew while it learns the new subject. Here that shows as what a subject LoRA picked up besides
the subject: training rooms and outfits leaking into probes, full-body probes collapsing to portraits.

What this does: per layer, one SVD pass finds the intruders I (the low-rank pre-filter first, as PEFT's use_lowrank:
only a layer it flags gets the full SVD, which decides). With the merged SVD W + dW = U S Vh, the intruders alone are
B_I @ A_I with B_I = U[:, I] sqrt(S[I]) and A_I = sqrt(S[I]) Vh[I, :]. Turning them down by lambda changes the layer's
weight change to

    dW' = dW + (lambda - 1) * B_I @ A_I

(lambda 1 is the input itself, 0 removes the intruders). Detection does not depend on lambda, so one pass makes the
output of every lambda asked for.

Our one deliberate difference from PEFT: PEFT truncates W' - W back to the adapter's rank r with another SVD, which
throws away part of the change, intruders or not. This keeps dW' exactly instead and saves it as a plain LoRA of rank
r + |I| for that layer: the original factors side by side with the new ones (as soup.cook does for an exact soup). The
original factors are untouched (bit for bit where the format has an alpha key, or alpha equals the rank); layers
without intruders are written exactly as they were.

PEFT's own warning applies: it "comes at a cost of task accuracy" (PEFT's wording): for these LoRAs, some of the
subject's likeness goes with the intruders, so turn down as little as the leaking needs (try 0.75, then 0.5) and
compare the probes. Not yet tested on real weights.

The base weights are the ones the LoRA was trained against: the run's own config (config.yaml next to the file, or
--config) names the model and its quantization (--quant overrides it); the transformer loads on the CPU and each
layer's weight is dequantized to fp32, moved to `device` for the SVDs and freed before the next layer. LoRA, PEFT, folded,
comfy_ab and kohya files are read and written in their own layout. DoRA, LoKr, OFT, BOFT, LoHa, GLoRA, diff files and
Wan 2.2 A14B (two experts) are refused: DoRA rescales the merged weight's columns, so no LoRA can hold its change.

    python -m rulztrainer.intruders <lora> [--lambda 0.75 0.5] [--top-k 10] [--threshold 0.5] [--no-lowrank]
        [--niter 320] [--device cpu|cuda:N] [--config <run config>] [--quant <fmt>] [--status <json>]
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import os
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from . import atomic
from . import combined as CB

log = logging.getLogger("rulztrainer")

TOP_K = 10  # PEFT's defaults
THRESHOLD = 0.5
LAMBDA = 0.75
NITER = 320

STATUS_EVERY = 2.0  # seconds: the status file is rewritten at least this often while the run is going
# the per-layer timing behind the ETA: perf_counter, as time.monotonic moves in ~16 ms steps on Windows and read a
# fast first layer as 0 s (an ETA of 0); a name of its own so tests can drive it
_clock = time.perf_counter
KOHYA_PREFIX = "lora_unet_"
_FACTOR_SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight")


class IntruderError(ValueError):
    """A refusal; the message names the file and the reason (shown as-is in the CLI and the WebUI)."""


# ---------------------------------------------------------------- detection (PEFT's)


def _calc_intruder_ids(W, W_merged, top_k, threshold_epsilon):
    """PEFT's _calc_intruder_ids: the indices (of the merged weight's top_k singular vectors) whose largest cosine to
    any singular vector of W is below the threshold, and the merged SVD. Only the top_k rows of the cosine matrix are
    computed (PEFT computes all and slices them: the same numbers)."""
    U_base = torch.linalg.svd(W, full_matrices=False)[0]  # only U: V (up to the size of W) goes before the second SVD
    U_merged, S_merged, V_merged = torch.linalg.svd(W_merged, full_matrices=False)
    cos_sim = (U_merged[:, :top_k].T @ U_base).abs().max(dim=1).values
    intruder_idcs = torch.where(cos_sim < threshold_epsilon)[0].tolist()
    return intruder_idcs, U_merged, S_merged, V_merged


def _detect_via_lowrank(W, W_merged, top_k, niter, threshold_epsilon):
    """PEFT's _detect_via_lowrank: the cheap pre-filter (randomized SVDs of the top_k directions)."""
    U_base, _S_base, _V_base = torch.svd_lowrank(W, q=top_k, niter=niter)
    U_merged, _S_merged, _V_merged = torch.svd_lowrank(W_merged, q=top_k, niter=niter)
    cos_sim = (U_merged.T @ U_base).abs().max(dim=1).values
    intruder_idcs = torch.where(cos_sim < threshold_epsilon)[0].tolist()
    return intruder_idcs


def layer_seed(name: str) -> int:
    """The fixed seed of a layer's low-rank pass (its name's checksum): the same file gives the same intruders."""
    return zlib.crc32(name.encode("utf-8"))


@contextlib.contextmanager
def _seeded(seed: int, device: torch.device):
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def find_intruders(W: torch.Tensor, dW: torch.Tensor, top_k: int = TOP_K, threshold: float = THRESHOLD,
                   lowrank: bool = True, niter: int = NITER, seed: int = 0, device="cpu"):
    """(indices, B_I, A_I) of one layer: W the base weight [out, in], dW the LoRA's change. B_I [out, k] and A_I
    [k, in] are fp32 on the CPU with B_I @ A_I = the intruders' part of the merged weight; k = 0 gives (idx [], None,
    None). The SVDs run on `device` (fp32 copies); the low-rank pre-filter under a fixed seed."""
    device = torch.device(device)
    W = W.to(device, torch.float32)
    W_merged = W + dW.to(device, torch.float32)
    q = max(1, min(int(top_k), *W.shape))
    if lowrank:
        with _seeded(seed, device):
            if not _detect_via_lowrank(W, W_merged, q, niter, threshold):
                return [], None, None
    idx, U, S, Vh = _calc_intruder_ids(W, W_merged, q, threshold)
    if not idx:
        return [], None, None
    root = S[idx].sqrt()
    B_I = (U[:, idx] * root).cpu()  # U[:, I] @ diag(S)[I, :].sqrt()
    A_I = (root[:, None] * Vh[idx, :]).cpu()  # diag(S)[:, I].sqrt() @ Vh[I, :]
    return idx, B_I, A_I


def reduced_change(dW: torch.Tensor, B_I, A_I, lam: float) -> torch.Tensor:
    """The new weight change of a layer: dW + (lambda - 1) * B_I @ A_I (dW itself without intruders)."""
    if B_I is None:
        return dW
    return dW + (lam - 1.0) * (B_I @ A_I)


# ---------------------------------------------------------------- reading a file


def _refusal_of_key(key: str) -> str | None:
    """Why a tensor key is not a plain LoRA's (None: it is a factor or an alpha)."""
    if key.endswith(".dora_scale"):
        return "a DoRA file (DoRA rescales the merged weight's columns, so no LoRA can hold its change)"
    if CB.is_combined_key(key):  # (a combined file's keys: before the ".lokr_" and ".oft_" tests, which its parts would match)
        return ("an OFT + LoRA file" if (CB.part_of_key(key) or ("",))[0] == "1"
                else "a combined adapter file (OFT / LoRA / LoKr parts in one file)")
    if ".lokr_" in key:
        return "a LoKr file"
    if ".boft_" in key:
        return "a BOFT file"
    if ".oft_" in key:
        return "an OFT file"
    if ".hada_" in key:
        return "a LoHa file"
    if key.endswith((".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight")):
        return "a GLoRA file"
    if key.endswith((".diff", ".diff_b")):
        return "a weight-difference (diff) file"
    if key.endswith(_FACTOR_SUFFIXES) or key.endswith(".alpha"):
        return None
    return "a file with tensors that are not LoRA factors or alphas"


def _layout_prefix(fmt: str) -> str:
    from .lora import COMFY_PREFIX, PEFT_PREFIX

    return {"peft": PEFT_PREFIX, "kohya": KOHYA_PREFIX}.get(fmt, COMFY_PREFIX)


def _scan(path) -> dict:
    """The header of a LoRA file read for what this tool needs, without loading its tensors: {"format", "meta",
    "stems": {stem without its prefix: {"down", "up", "alpha" (keys), "rank", "out", "in"}}}. IntruderError for
    anything that is not a plain LoRA."""
    from . import ckptnames
    from .lora import file_format

    path = Path(path)
    name = path.name
    if not path.is_file():
        raise IntruderError(f"{name}: not a file")
    if ckptnames.split_expert(path.stem)[1] is not None:
        raise IntruderError(f"{name}: a Wan 2.2 A14B expert file (two experts: this tool reduces one transformer's "
                            "LoRA)")
    try:
        with safe_open(str(path), "pt") as f:
            keys = list(f.keys())
            meta = dict(f.metadata() or {})
            shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys}
    except Exception as e:  # noqa: BLE001
        raise IntruderError(f"{name}: not a readable safetensors file ({type(e).__name__}: {e})") from e
    if not keys:
        raise IntruderError(f"{name}: the file holds no tensors")
    for key in keys:
        why = _refusal_of_key(key)
        if why:
            raise IntruderError(f"{name}: {why} ({key})")
    network = str(meta.get("rulztrainer_network") or "")
    if network in ("lokr", "oft") + CB.COMBINED_KINDS:
        raise IntruderError(f"{name}: a {'LoKr' if network == 'lokr' else CB.display_name(network) if CB.is_combined(network) else 'OFT'} "
                            "file (its metadata says so)")
    if meta.get("rulztrainer_dora") or '"dora_wd": true' in str(meta.get("ss_network_args", "")).lower():
        raise IntruderError(f"{name}: a DoRA file (DoRA rescales the merged weight's columns, so no LoRA can hold "
                            "its change)")
    fmt = file_format(path)
    prefix = _layout_prefix(fmt)
    stems: dict[str, dict] = {}
    for key in keys:
        end = next((e for e in _FACTOR_SUFFIXES + (".alpha",) if key.endswith(e)), None)
        stem = key[: -len(end)]
        if not stem.startswith(prefix):
            raise IntruderError(f"{name}: {key} does not start with {prefix!r}, as a {fmt} file's keys do (text "
                                "encoder layers, or two layouts in one file)")
        entry = stems.setdefault(stem[len(prefix):], {})
        part = {".lora_down.weight": "down", ".lora_A.weight": "down", ".lora_up.weight": "up",
                ".lora_B.weight": "up", ".alpha": "alpha"}[end]
        if part in entry:
            raise IntruderError(f"{name}: {stem} has two {part} tensors")
        entry[part] = key
    for stem, entry in stems.items():
        if "down" not in entry or "up" not in entry:
            raise IntruderError(f"{name}: {stem} has no complete down / up pair")
        down, up = shapes[entry["down"]], shapes[entry["up"]]
        if len(down) != 2 or len(up) != 2 or down[0] != up[1]:
            raise IntruderError(f"{name}: {stem} is not a plain LoRA pair of matrices (down {down}, up {up})")
        entry.update(rank=down[0], out=up[0], **{"in": down[1]})
        if "alpha" in entry and shapes[entry["alpha"]] not in ((), (1,)):
            raise IntruderError(f"{name}: the alpha of {stem} is not a single number")
    if fmt == "peft":
        try:
            cfg = {k.removeprefix(_peft_prefix()): v
                   for k, v in json.loads(meta.get("lora_adapter_metadata") or "{}").items()}
            for stem, entry in stems.items():
                alpha = (cfg.get("alpha_pattern") or {}).get(stem, cfg.get("lora_alpha"))
                if alpha is not None and float(alpha) != entry["rank"]:
                    raise _alpha_refusal(name, alpha, entry["rank"], stem)
        except IntruderError:  # (a ValueError too)
            raise
        except (ValueError, TypeError, AttributeError) as e:
            raise IntruderError(f"{name}: its PEFT metadata (lora_adapter_metadata) cannot be read "
                                f"({type(e).__name__}: {e})") from e
    return {"format": fmt, "meta": meta, "stems": stems}


def _peft_prefix() -> str:
    from .lora import PEFT_PREFIX

    return PEFT_PREFIX


def _alpha_refusal(name, alpha, rank, layer) -> IntruderError:
    return IntruderError(f"{name}: its PEFT metadata sets alpha {float(alpha):g} for rank {rank} on {layer}: ComfyUI "
                         "and diffusers would read it at different strengths")


def _find_run_config(lora_path) -> Path | None:
    p = Path(lora_path).parent / "config.yaml"
    return p if p.is_file() else None


def _expert_pair_config(config_path) -> bool:
    """Does this run config train Wan 2.2 A14B (an expert pair)? False when it cannot tell."""
    try:
        from .archs import arch_by_name
        from .config import TrainConfig

        cfg = TrainConfig.load_report(config_path)[0]
        return bool(getattr(arch_by_name(cfg.arch_name()), "expert_pair", False))
    except Exception:  # noqa: BLE001 (an unreadable config or an unknown family: reduce_file reads it again)
        return False


def check_file(lora_path) -> dict:
    """Cheap check, no model load, no GPU. Refuses (IntruderError): DoRA files (.dora_scale keys), LoKr, OFT, BOFT,
    LoHa, GLoRA, full-diff files, fine-tune delta files, and any file with tensor keys that are not plain LoRA
    factors / alphas; Wan 2.2 A14B LoRAs (two experts, like the soup). Returns
    {"format": one of lora.LORA_FORMATS, "layers": int, "ranks": sorted list of ints,
     "run_config": str path of the run's saved config, or None when none was found next to the file}."""
    info = _scan(lora_path)
    config = _find_run_config(lora_path)
    if config is not None and _expert_pair_config(config):
        raise IntruderError(f"{Path(lora_path).name}: a Wan 2.2 A14B LoRA (two experts: this tool reduces one "
                            "transformer's LoRA)")
    return {"format": info["format"], "layers": len(info["stems"]),
            "ranks": sorted({e["rank"] for e in info["stems"].values()}),
            "run_config": str(config) if config is not None else None}


def _lam_text(lam: float) -> str:
    return f"{lam:g}"


def output_path(lora_path, lam: float, top_k: int = TOP_K, threshold: float = THRESHOLD) -> Path:
    """<stem>_intruders-l0.75.safetensors next to the input (lam formatted with :g, so 0.5 -> l0.5);
    "-k{top_k}" and "-t{threshold:g}" appended before the suffix when they are not the defaults."""
    p = Path(lora_path)
    tail = f"_intruders-l{_lam_text(lam)}"
    if int(top_k) != TOP_K:
        tail += f"-k{int(top_k)}"
    if float(threshold) != THRESHOLD:
        tail += f"-t{float(threshold):g}"
    return p.with_name(p.stem + tail + ".safetensors")


class _Layer:
    """One LoRA layer as the file holds it: down [r, in], up [out, r] in the file's dtype, the file's alpha (None when
    it has none) and the scale ComfyUI applies, alpha / rank (1 without an alpha)."""

    def __init__(self, name, down, up, alpha, scale):
        self.name, self.down, self.up, self.alpha, self.scale = name, down, up, alpha, scale
        self.rank = int(down.shape[0])
        self.module = name  # the base model's module name (kohya: mapped from the stem)

    def delta(self) -> torch.Tensor:
        """The layer's weight change [out, in] in fp32, as ComfyUI applies it."""
        return (self.up.float() @ self.down.float()) * self.scale


def _widest_dtype(layers: dict) -> torch.dtype:
    """The save dtype: the file's own when all its factors share one, else fp32 (no layer is rounded down)."""
    dts = {t.dtype for layer in layers.values() for t in (layer.down, layer.up)}
    return next(iter(dts)) if len(dts) == 1 else torch.float32


def _read_layers(path, info: dict) -> dict[str, _Layer]:
    from .lora import read_peft_metadata

    path = Path(path)
    state = load_file(str(path))
    peft = read_peft_metadata(path) if info["format"] == "peft" else {}
    alpha_pattern = peft.get("alpha_pattern") or {}
    out = {}
    for name, e in sorted(info["stems"].items()):
        down, up = state[e["down"]], state[e["up"]]
        rank = down.shape[0]
        if "alpha" in e:
            alpha = float(state[e["alpha"]])
        else:  # a PEFT file keeps its alpha in the metadata (per module where it differs); else scale 1
            alpha = alpha_pattern.get(name, peft.get("lora_alpha"))
            alpha = float(alpha) if alpha is not None else None
        scale = alpha / rank if alpha is not None else 1.0
        if info["format"] not in ("comfy", "kohya") and scale != 1.0:  # no alpha key to carry it on
            raise _alpha_refusal(path.name, alpha, rank, name)
        out[name] = _Layer(name, down, up, alpha if "alpha" in e else None, scale)
    return out


# ---------------------------------------------------------------- the base model


def kohya_map(module_names) -> dict[str, list[str]]:
    """{kohya key (the stem without lora_unet_): [module names]} for a model's modules, the mapping load_lora_weights
    and the exporter use: the module name with its dots turned to underscores, SDXL's facade (any module starting
    with "unet.") mapping only its unet layers, without that prefix. More than one name under a key is ambiguous
    (the caller refuses only when a file uses that key)."""
    names = [n for n in module_names if n]
    unet = any(n.startswith("unet.") for n in names)
    out: dict[str, list[str]] = {}
    for name in names:
        if unet and not name.startswith("unet."):
            continue
        out.setdefault(name.removeprefix("unet.").replace(".", "_"), []).append(name)
    return out


def _model_label(cfg) -> str:
    value = cfg.transformer_file if cfg.model_source == "files" and cfg.transformer_file else cfg.model_path
    return Path(value).name if value and Path(value).exists() else str(value or "")


def load_base_model(cfg, quant: str | None = None, log_fn=None):
    """The base transformer the run's LoRA was trained against, on the CPU as the run's quantization loads it, with no
    LoRA modules in it: (model, {"model": the model's name, "quant": the quantization}). The family's own loader:
    comfy_files.resolve_downloads (files the run already fetched), Arch.resolve_for_config, archs.detect_arch and
    Arch.get_transformer(cfg, model_dir, device="cpu"), with the config's device, multi_gpu and block_swap set so
    nothing goes to a GPU."""
    import dataclasses

    from .archs import detect_arch, get_arch
    from .comfy_files import resolve_downloads

    cfg = dataclasses.replace(cfg, device="cpu", multi_gpu="off", block_swap=0)
    if quant:
        cfg = dataclasses.replace(cfg, transformer_quant=quant)
    cfg = resolve_downloads(cfg)
    arch = get_arch(cfg)
    model_dir = arch.resolve_for_config(cfg)
    arch = detect_arch(cfg, model_dir)
    if getattr(arch, "expert_pair", False):
        raise IntruderError(f"{arch.label}: two experts; this tool reduces one transformer's LoRA")
    cfg = dataclasses.replace(cfg, model_arch=arch.name)
    _log(log_fn, f"Loading {arch.label} ({_model_label(cfg)}, quant {cfg.transformer_quant}) on the CPU")
    model = arch.get_transformer(cfg, model_dir, device="cpu")
    from . import lora_merge

    lora_merge.require_merged(model, cfg, "the base model")  # (the run's merge_loras: the base the LoRA trained on)
    return model, {"model": _model_label(cfg), "quant": str(cfg.transformer_quant)}


def _log(log_fn, message: str) -> None:
    if log_fn is not None:
        log_fn(message)
    else:
        log.info("%s", message)


def _linear_modules(model) -> dict:
    from .lora import _is_linear_like

    return {n: m for n, m in model.named_modules() if n and _is_linear_like(m)}


def _resolve_modules(name: str, layers: dict[str, _Layer], fmt: str, modules: dict) -> None:
    """Set each layer's `module` (the model's name for it), refusing a layer the model does not have."""
    from .lora import LM_PREFIX

    kmap = kohya_map(modules) if fmt == "kohya" else None
    missing = []
    for layer in layers.values():
        if kmap is not None:
            found = kmap.get(layer.name, [])
            if len(found) > 1:
                raise IntruderError(f"{name}: the kohya name {KOHYA_PREFIX}{layer.name} is ambiguous in the base "
                                    f"model ({found[0]} and {found[1]})")
            layer.module = found[0] if found else None
        else:
            # (Ostris MGIT's files call the model's layers.N... language_model.layers.N...: Arch.lora_file_view)
            layer.module = next((n for n in (layer.name, layer.name.removeprefix(LM_PREFIX)) if n in modules), None)
        if layer.module is None:
            missing.append(layer.name)
    if missing:
        raise IntruderError(f"{name}: {len(missing)} of {len(layers)} layers are not in the base model (e.g. "
                            f"{missing[0]}): another model than the run's config names, or another config?")


# ---------------------------------------------------------------- status


class _Status:
    """The progress file: rewritten atomically at every state change and at most every STATUS_EVERY seconds otherwise."""

    def __init__(self, path, outs):
        self.path = Path(path) if path else None
        self.data = {"state": "checking", "layer": 0, "layers": 0, "current": "", "directions": 0, "eta_s": None,
                     "outs": [str(o) for o in outs], "error": None}
        self.last = 0.0

    def update(self, force: bool = False, **fields) -> None:
        changed = "state" in fields and fields["state"] != self.data["state"]
        self.data.update(fields)
        if self.path is None:
            return
        now = time.monotonic()
        if force or changed or now - self.last >= STATUS_EVERY:
            self.last = now
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with atomic.writing(self.path) as tmp:
                    tmp.write_text(json.dumps(self.data), encoding="utf-8")
            except OSError:
                log.debug("intruders status not written", exc_info=True)


# ---------------------------------------------------------------- writing the outputs


def _stub(rank: int, alpha: float, down: torch.Tensor, up: torch.Tensor):
    parts = {"lora_down": down.contiguous(), "lora_up": up.contiguous()}
    return SimpleNamespace(kind="lora", alpha=float(alpha), rank=int(rank), factor=8, trainable=True,
                           adapter_params=lambda parts=parts: parts)


def build_stubs(layers: dict[str, _Layer], found: dict, lam: float, fmt: str) -> dict:
    """{module name: stub} for lora.save_lora: every layer as it was, a layer with intruders (found: {name: (B_I,
    A_I)}) with the new rows beside its factors. Formats with an alpha key (comfy, kohya) keep the layer's scale (alpha
    x r_new / r) and divide the added rows by it; the others (peft, folded, comfy_ab) read at scale 1 (_read_layers
    refuses a file whose alpha says otherwise)."""
    has_alpha = fmt in ("comfy", "kohya")
    stubs = {}
    for name, layer in layers.items():
        alpha = layer.alpha if layer.alpha is not None else float(layer.rank)
        down, up = layer.down, layer.up
        if name not in found:
            stubs[layer.module] = _stub(layer.rank, alpha if has_alpha else layer.rank, down, up)
            continue
        B_I, A_I = found[name]
        extra = (lam - 1.0) * B_I
        if has_alpha:
            extra = extra / layer.scale
        rank = layer.rank + B_I.shape[1]
        stubs[layer.module] = _stub(rank, alpha * rank / layer.rank if has_alpha else rank,
                                    torch.cat([down.float(), A_I.float()], 0),
                                    torch.cat([up.float(), extra.float()], 1))
    return stubs


def _output_metadata(info: dict, report: dict, source: str, lam: float, per_layer: dict, stubs: dict) -> dict:
    from .lora import FORMAT_META_KEYS

    meta = {k: v for k, v in info["meta"].items() if k not in FORMAT_META_KEYS}
    ranks = [s.rank for s in stubs.values()]
    meta["rulztrainer_intruders"] = json.dumps({
        "source": source, "lambda": lam, "top_k": report["top_k"], "threshold": report["threshold"],
        "lowrank": report["lowrank"], "niter": report["niter"], "base": report["base"], "layers": report["layers"],
        "layers_with": report["layers_with"], "directions": report["directions"], "per_layer": per_layer})
    meta["ss_network_dim"] = str(max(ranks))
    meta["ss_network_alpha"] = str(float(max(s.alpha for s in stubs.values()))) if info["format"] in (
        "comfy", "kohya") else str(max(ranks))
    return meta


def _publish(tmp: Path, out: Path, name: str) -> None:
    """tmp becomes out without ever replacing a file that is there: a hard link fails if out exists; a file system
    without hard links falls back to a check and a move."""
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise IntruderError(f"{name}: {out.name} exists already (never overwritten: move or delete it)") from None
    except OSError:
        if out.exists():
            raise IntruderError(f"{name}: {out.name} exists already (never overwritten: move or delete it)") from None
        os.replace(tmp, out)


def summary(report: dict) -> str:
    """The report as the lines the CLI prints."""
    top = sorted(report["per_layer"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    lines = [f"{report['directions']} intruder directions in {report['layers_with']} of {report['layers']} layers "
             f"(top {report['top_k']}, threshold {report['threshold']:g}, "
             f"{'low-rank pre-filter' if report['lowrank'] else 'full SVD'}) in {report['seconds']:.0f} s on "
             f"{report['device']}"]
    if top:
        lines.append("most directions: " + ", ".join(f"{n} {k}" for n, k in top))
    lines += [f"wrote {o}" for o in report["outs"]]
    return "\n".join(lines)


# ---------------------------------------------------------------- the whole job


def _validate_args(lambdas, top_k, threshold, niter) -> list[float]:
    lams = []
    for lam in lambdas:
        lam = float(lam)
        if not 0.0 <= lam < 1.0:
            raise IntruderError(f"lambda {lam:g}: it must be at least 0 and below 1 (1.0 is the input itself)")
        if lam not in lams:
            lams.append(lam)
    if not lams:
        raise IntruderError("no lambda given")
    if int(top_k) < 1:
        raise IntruderError("top_k must be 1 or more")
    if not 0.0 < float(threshold) <= 1.0:
        raise IntruderError("threshold must be above 0 and at most 1")
    if int(niter) < 1:
        raise IntruderError("niter must be 1 or more")
    return lams


def reduce_file(lora_path, lambdas=(LAMBDA,), top_k=TOP_K, threshold=THRESHOLD, lowrank=True, niter=NITER,
                device="cpu", config=None, quant=None, status=None, log_fn=None) -> dict:
    """Load the base model on the CPU with the run config's own family loader, do one detection pass per layer (the
    SVDs on `device`), write one new LoRA file per lambda next to the input. Never overwrites: if any output exists,
    IntruderError before any model load. Returns the report:
    {"source": str, "outs": [str, ...], "layers": int, "layers_with": int, "directions": int,
     "per_layer": {module name: k (only layers with intruders)}, "seconds": float, "device": str,
     "base": {"model": str, "quant": str}, "lambdas": [...], "top_k": int, "threshold": float, "lowrank": bool,
     "niter": int}
    status: optional path of a JSON file, rewritten atomically (rulztrainer/atomic.py) at most every 2 s and at
    every state change:
      {"state": "checking" | "loading" | "running" | "saving" | "done" | "failed",
       "layer": int, "layers": int, "current": str, "directions": int (found so far),
       "eta_s": float | None, "outs": [str, ...], "error": str | None,
       "report": {...the report above...} (only when state is "done")}
    """
    path = Path(lora_path)
    try:
        lams = _validate_args(lambdas, top_k, threshold, niter)
    except IntruderError as e:
        _Status(status, []).update(force=True, state="failed", error=str(e))
        raise
    outs = [output_path(path, lam, top_k, threshold) for lam in lams]
    st = _Status(status, outs)
    st.update(force=True, state="checking")
    t0 = time.monotonic()
    try:
        return _reduce(path, lams, outs, int(top_k), float(threshold), bool(lowrank), int(niter), str(device),
                       config, quant, st, log_fn, t0)
    except BaseException as e:  # noqa: BLE001 (the status says why; the caller gets the exception)
        st.update(force=True, state="failed", error=str(e) or type(e).__name__)
        raise


def _reduce(path, lams, outs, top_k, threshold, lowrank, niter, device, config, quant, st, log_fn, t0) -> dict:
    from .lora import dense_weight, save_lora

    name = path.name
    info = _scan(path)
    if len({str(o) for o in outs}) != len(outs):
        raise IntruderError(f"{name}: two lambdas give the same output name ({', '.join(f'{x:g}' for x in lams)}): "
                            "use values that differ at 6 digits")
    for out in outs:
        if out.exists():
            raise IntruderError(f"{name}: {out.name} exists already (never overwritten: move or delete it)")
    cfg_path = Path(config) if config else _find_run_config(path)
    if cfg_path is None or not cfg_path.is_file():
        raise IntruderError(f"{name}: no run config found next to the file (config.yaml): give one with --config "
                            "(the file's run folder holds it; the base model comes from it)")
    if _expert_pair_config(cfg_path):
        raise IntruderError(f"{name}: a Wan 2.2 A14B LoRA (two experts: this tool reduces one transformer's LoRA)")
    from .config import TrainConfig

    try:
        cfg = TrainConfig.load_report(cfg_path)[0]
    except Exception as e:  # noqa: BLE001
        raise IntruderError(f"{cfg_path}: cannot read the run config ({type(e).__name__}: {e})") from e
    layers = _read_layers(path, info)
    fmt = info["format"]
    dtype = _widest_dtype(layers)

    st.update(force=True, state="loading", layers=len(layers))
    model, base = load_base_model(cfg, quant, log_fn)
    modules = None
    try:
        modules = _linear_modules(model)
        _resolve_modules(name, layers, fmt, modules)
        _log(log_fn, f"{name}: {len(layers)} layers ({fmt}), top_k {top_k}, threshold {threshold:g}, "
                     f"{'low-rank pre-filter, ' if lowrank else ''}SVDs on {device}")
        st.update(force=True, state="running", layer=0, layers=len(layers))
        found: dict[str, tuple] = {}
        per_layer: dict[str, int] = {}
        started = _clock()
        for i, (lname, layer) in enumerate(layers.items(), 1):
            st.update(current=layer.module, layer=i - 1)
            dW = layer.delta()
            W = dense_weight(modules[layer.module]).float()
            if W.dim() != 2 or tuple(W.shape) != tuple(dW.shape):
                raise IntruderError(f"{name}: {layer.module}: the base weight is {tuple(W.shape)} but the LoRA's "
                                    f"change is {tuple(dW.shape)}: another model than the run's config names?")
            if float(dW.abs().max()) > 0:
                idx, B_I, A_I = find_intruders(W, dW, top_k, threshold, lowrank, niter, layer_seed(layer.module),
                                               device)
                if idx:
                    found[lname] = (B_I, A_I)
                    per_layer[layer.module] = len(idx)
            del W, dW
            done = _clock() - started
            st.update(layer=i, directions=sum(per_layer.values()), eta_s=done / i * (len(layers) - i))
            if i % 50 == 0:
                _log(log_fn, f"{i}/{len(layers)} layers, {sum(per_layer.values())} intruder directions so far")
    finally:
        del model, modules
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {"source": str(path), "outs": [str(o) for o in outs], "layers": len(layers), "layers_with": len(found),
              "directions": sum(per_layer.values()), "per_layer": per_layer, "seconds": 0.0, "device": device,
              "base": base, "lambdas": lams, "top_k": top_k, "threshold": threshold, "lowrank": lowrank,
              "niter": niter}
    st.update(force=True, state="saving", current="", eta_s=0.0)
    for lam, out in zip(lams, outs):
        if out.exists():  # (made while this ran)
            raise IntruderError(f"{name}: {out.name} exists already (never overwritten: move or delete it)")
        stubs = build_stubs(layers, found, lam, fmt)
        tmp = out.with_name(out.name + ".part")  # (not .safetensors: nothing lists it)
        try:
            save_lora(stubs, tmp, metadata=_output_metadata(info, report, name, lam, per_layer, stubs), dtype=dtype,
                      fmt=fmt)
            _publish(tmp, out, name)
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()
        del stubs
        _log(log_fn, f"wrote {out}")
    report["seconds"] = time.monotonic() - t0
    st.update(force=True, state="done", report=report, eta_s=0.0)
    return report


# ---------------------------------------------------------------- command line


def main(argv=None) -> int:
    """python -m rulztrainer.intruders <lora> [--lambda 0.75 0.5] [--top-k 10] [--threshold 0.5]
         [--no-lowrank] [--niter 320] [--device cpu|cuda:N] [--config <run config file>] [--quant <fmt>]
         [--status <json path>]
    Exit 0 done, 2 refused (IntruderError: message on stderr), 1 failed (traceback in the log, error in status)."""
    ap = argparse.ArgumentParser(prog="python -m rulztrainer.intruders", description=__doc__.split("\n\n")[0])
    ap.add_argument("lora", help="the finished LoRA file")
    ap.add_argument("--lambda", dest="lambdas", type=float, nargs="+", default=[LAMBDA],
                    help="how far to turn the intruders down (0 <= lambda < 1; one file per value)")
    ap.add_argument("--top-k", type=int, default=TOP_K, help="top singular directions checked per layer")
    ap.add_argument("--threshold", type=float, default=THRESHOLD,
                    help="a direction is an intruder when its largest cosine to the base's is below this")
    ap.add_argument("--no-lowrank", dest="lowrank", action="store_false", help="full SVDs only (slower)")
    ap.add_argument("--niter", type=int, default=NITER, help="iterations of the low-rank pre-filter")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda:N for the SVDs")
    ap.add_argument("--config", default=None, help="the run's config.yaml (default: the one next to the LoRA)")
    ap.add_argument("--quant", default=None, help="load the base with this quantization instead of the run's")
    ap.add_argument("--status", default=None, help="write progress to this JSON file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report = reduce_file(args.lora, args.lambdas, args.top_k, args.threshold, args.lowrank, args.niter,
                             args.device, args.config, args.quant, args.status, print)
    except IntruderError as e:
        print(f"intruders: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        log.exception("intruders failed")
        return 1
    print(summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
