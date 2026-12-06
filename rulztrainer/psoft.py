"""PSOFT (network_type "psoft"): orthogonal fine-tuning inside each layer's top-r singular directions.

Source: "Efficient Orthogonal Fine-Tuning with Principal Subspace Adaptation" (PSOFT, https://openreview.net/forum?id=FSHrinMArK)
and PEFT 0.22.0 (src/peft/tuners/psoft/, Apache-2.0, Copyright The HuggingFace Team), whose layer this follows.

For a layer weight W [out, in] the top-r singular triplets give a frozen basis A = V_r^T [r, in] (row-orthonormal) and
B = U_r diag(S_r) [out, r]. What trains is an r x r transform R' of that subspace, and the layer's added weight is

    delta W = B (R' - I) A,    forward: y = base(x) + ((dropout(x) A^T) D^T) B^T,  D = R' - I,

with R = Cayley(Q) (orthogonal, Q = psoft_rot - psoft_rot^T, the convention this trainer's OFT uses for oft_blocks) and,
with psoft_scales, R' = diag(vb) R diag(va) (PEFT's mag_b and mag_a, both on). psoft_orthogonal false: R = I + psoft_rot,
a free matrix. The rotation starts at zero, so R' = I and the delta is exactly 0 at step 0.

PEFT scales B by 1 / (alpha / r) and the delta by alpha / r, so alpha cancels: here B carries no scale and lora_alpha has
no effect (every PSOFT wrapper is made with alpha = rank). PEFT packs only the upper triangle of Q; the full
matrix here spans the same rotations, and with Adam a step moves Q about twice as far.

Saved file: down = A [r, in], up = B (R' - I) [out, r], scale 1: a plain LoRA of rank r that gives exactly delta W for the
base weights the SVD was taken from (export_factors). The native tensors (rotation, magnitudes and the basis) are what a
resumed run reads (adapter_native.safetensors beside lora.safetensors in a state folder); the SVD runs once, in
prepare(), never when a model is built, mirrored or resumed.
"""
from __future__ import annotations

import itertools
import json
import logging
import secrets
import time
from types import SimpleNamespace

import torch
from torch import nn

log = logging.getLogger("rulztrainer")

SVD_BACKENDS = ("lowrank", "full")
DEFAULTS = {"svd": "lowrank", "niter": 10, "scales": True, "orthogonal": True}
SEED = 0  # the lowrank SVD's fixed seed (PEFT's random_seed default): the basis is the same every time
PARTS = ("psoft_rot", "psoft_vb", "psoft_va")  # the trainable tensors; psoft_A / psoft_B are the frozen basis
NATIVE_FILE = "adapter_native.safetensors"
NOTE = "exact for the base weights it trained on"
REFUSE_FILE = ("PSOFT continues only from a training state folder (state_<step>), not from a LoRA file: the file holds "
               "the converted LoRA")

# a new number for every basis made or loaded: lets a mirror skip copying one it has. It starts at a random point so
# two processes (two runs sending states to one long-lived render worker) do not hand out the same numbers
_BASIS_TAGS = itertools.count(secrets.randbits(52) + 1)
_LAZY = {"warned": False}


def clamp_rank(rank: int, in_features: int, out_features: int) -> int:
    """The rank a layer gets: the asked one, at most the layer's smaller side."""
    return max(1, min(int(rank), int(in_features), int(out_features)))


def settings(cfg) -> dict:
    """The PSOFT settings of a TrainConfig (or any object / dict with the psoft_* fields)."""
    def get(name, default):
        return (cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default))

    return validate({"svd": str(get("psoft_svd", DEFAULTS["svd"])), "niter": int(get("psoft_svd_niter", DEFAULTS["niter"])),
                     "scales": bool(get("psoft_scales", DEFAULTS["scales"])),
                     "orthogonal": bool(get("psoft_orthogonal", DEFAULTS["orthogonal"]))})


def validate(s: dict) -> dict:
    s = {**DEFAULTS, **{k: v for k, v in s.items() if k in DEFAULTS}}
    if s["svd"] not in SVD_BACKENDS:
        raise ValueError(f"psoft_svd must be one of {SVD_BACKENDS}, got {s['svd']!r}")
    if int(s["niter"]) < 0:
        raise ValueError("psoft_svd_niter must be 0 or more")
    s["niter"], s["scales"], s["orthogonal"] = int(s["niter"]), bool(s["scales"]), bool(s["orthogonal"])
    return s


# ---------------------------------------------------------------- the math


@torch.no_grad()
def basis(weight: torch.Tensor, rank: int, svd: str = "lowrank", niter: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """(A [r, in], B [out, r]) in fp32 on weight's device from the top-r singular triplets of `weight` [out, in]:
    A = V_r^T (row-orthonormal), B = U_r diag(S_r). "lowrank" is torch.svd_lowrank(q=r, niter) seeded with SEED inside
    fork_rng (the global random state is left as it was, the device's included); "full" is torch.linalg.svd. Only the
    CPU generator and the weight's own GPU are seeded: torch.manual_seed would also reseed every other GPU, whose
    state fork_rng does not put back (a data-parallel run's replicas would lose the run's seed)."""
    w = weight.detach().float()
    r = min(int(rank), *w.shape)
    if svd == "full":
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        a, b = vh[:r].contiguous(), (u[:, :r] * s[:r]).contiguous()
    elif svd == "lowrank":
        devices = [w.device] if w.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(SEED)
            if devices:
                with torch.cuda.device(w.device):
                    torch.cuda.manual_seed(SEED)
            u, s, v = torch.svd_lowrank(w, q=r, niter=int(niter))
        a, b = v[:, :r].t().contiguous(), (u[:, :r] * s[:r]).contiguous()
    else:
        raise ValueError(f"psoft_svd must be one of {SVD_BACKENDS}, got {svd!r}")
    return a, b


def rotation(rot: torch.Tensor, vb: torch.Tensor, va: torch.Tensor, orthogonal: bool = True) -> torch.Tensor:
    """R' [r, r] in fp32: Cayley(rot - rot^T) (orthogonal) or I + rot (free), times the magnitude vectors when there
    are some: diag(vb) R diag(va)."""
    from .lora import oft_rotation

    if orthogonal:
        r = oft_rotation(rot.float()[None], 0.0)[0]
    else:
        r = torch.eye(rot.shape[-1], device=rot.device, dtype=torch.float32) + rot.float()
    if vb.numel():
        r = vb.float()[:, None] * r * va.float()[None, :]
    return r


def delta_matrix(rot: torch.Tensor, vb: torch.Tensor, va: torch.Tensor, orthogonal: bool = True) -> torch.Tensor:
    """D = R' - I in fp32. Formed in fp32 and only then cast to a bf16 input's dtype: R' cast first and I subtracted
    afterwards would cancel a small rotation."""
    r = rotation(rot, vb, va, orthogonal)
    return r - torch.eye(r.shape[-1], device=r.device, dtype=r.dtype)


def _frozen_round() -> int | None:
    """The render round when adapters are frozen and gradients off (samples, probes), else None."""
    from . import lora

    return lora._FROZEN["round"] if lora._FROZEN["depth"] and not torch.is_grad_enabled() else None


def up_of(m) -> torch.Tensor:
    """B (R' - I) [out, r] in fp32: the saved file's up factor, which the forward uses too. Training forwards always
    recompute it; inside lora.frozen_adapters() without gradients it is kept for the render round (keyed on the round,
    the basis and the trainable tensors' storage and version, as DoRA's norm is), so a sample's denoising steps do one
    Cayley solve per layer, not one per step."""
    s = m.psoft_cfg
    round_ = _frozen_round()
    key = None
    if round_ is not None:
        key = (round_, bool(s["orthogonal"]), getattr(m, "_psoft_tag", None),
               *((p.data_ptr(), p._version) for p in (m.psoft_rot, m.psoft_vb, m.psoft_va)))
        cached = getattr(m, "_psoft_d", None)
        if cached is not None and cached[0] == key:
            return cached[1]
    d = delta_matrix(m.psoft_rot, m.psoft_vb, m.psoft_va, s["orthogonal"])
    up = m.psoft_B.to(d.device).float() @ d
    m._psoft_d = (key, up) if key is not None else None
    return up


def added(m, x: torch.Tensor) -> torch.Tensor:
    """The layer's added output for x: (dropout(x) A^T) (B D)^T in x's dtype, with B D formed in fp32 (as the saved
    file's up factor is) before the cast: D cast on its own would lose a small rotation in fp16 that the file keeps.
    The basis is frozen (a buffer): gradients reach psoft_rot / psoft_vb / psoft_va only."""
    if m.psoft_A.numel() == 0 or m.psoft_A.shape[0] != m.psoft_rot.shape[0]:
        ensure_basis(m)
    h = m.dropout(x)
    a = m.psoft_A.to(x.device, x.dtype)
    up = up_of(m).to(x.device, x.dtype)
    return nn.functional.linear(nn.functional.linear(h, a), up)


@torch.no_grad()
def delta_weight(m) -> torch.Tensor:
    """delta W [out, in] in fp32: B (R' - I) A."""
    if m.psoft_A.numel() == 0 or m.psoft_A.shape[0] != m.psoft_rot.shape[0]:
        ensure_basis(m)
    d = delta_matrix(m.psoft_rot, m.psoft_vb, m.psoft_va, m.psoft_cfg["orthogonal"]).to(m.psoft_A.device)
    return m.psoft_B.float() @ d @ m.psoft_A.float()


def export_factors(parts: dict, a: torch.Tensor, b: torch.Tensor, scales: bool = True,
                   orthogonal: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [r, in], up [out, r]) in fp32 of a plain LoRA at scale 1 with up @ down = B (R' - I) A: down = A,
    up = B (R' - I). `parts` holds the native trainable tensors ("psoft_rot", and "psoft_vb" / "psoft_va" with scales),
    a, b the basis; a function, not only a wrapper method, because the stubs a caller saves with are plain objects."""
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        raise ValueError("a PSOFT layer without its basis cannot be exported (the SVD has not run: psoft.prepare, or a "
                         "state's adapter_native.safetensors)")
    rot = parts["psoft_rot"].detach()
    empty = rot.new_zeros(0)
    vb, va = (parts["psoft_vb"].detach(), parts["psoft_va"].detach()) if scales else (empty, empty)
    d = delta_matrix(rot, vb, va, orthogonal)
    af, bf = a.detach().float().to(d.device), b.detach().float().to(d.device)
    return af.contiguous(), (bf @ d).contiguous()


def lora_view(m) -> SimpleNamespace:
    """A PSOFT wrapper (or lora_state snapshot) as the plain LoRA module lora.export_state_dict and save_lora read
    (lora.plain_view; delora.lora_view is DeLoRA's): down = A, up = B (R' - I), alpha = rank, scale 1, multiplier 1.
    A stand-in without the basis is refused: PSOFT takes part in no race, weight average of stand-ins or fine-tune
    extraction."""
    if not hasattr(m, "export_factors") or getattr(m, "psoft_cfg", None) is None:
        raise ValueError("a PSOFT layer can only be saved from the trainer's own wrapper or a lora_state snapshot, which "
                         "hold its basis (this caller's stand-in has none)")
    down, up = m.export_factors()
    rank = int(down.shape[0])
    parts = {"lora_down": down.detach(), "lora_up": up.detach()}
    s = validate(m.psoft_cfg)
    return SimpleNamespace(kind="lora", alpha=float(rank), scale=1.0, rank=rank, factor=getattr(m, "factor", 8),
                           block=getattr(m, "block", 32), constraint=0.0, dora=False, multiplier=1.0,
                           trainable=getattr(m, "trainable", True), adapter_params=lambda parts=parts: parts,
                           trained_as={"kind": "psoft", "rank": rank, "svd": s["svd"], "niter": s["niter"],
                                       "scales": s["scales"], "orthogonal": s["orthogonal"], "note": NOTE})


# ---------------------------------------------------------------- the basis of a wrapper


@torch.no_grad()
def set_basis(m, a: torch.Tensor, b: torch.Tensor, tag: int | None = None) -> None:
    """Give a wrapper its basis (fp32, on its trainable tensors' device); a new tag says it is a new basis."""
    dev = m.psoft_rot.device
    m.psoft_A = a.detach().float().to(dev).contiguous()
    m.psoft_B = b.detach().float().to(dev).contiguous()
    m._psoft_tag = next(_BASIS_TAGS) if tag is None else int(tag)
    m._psoft_basis_cpu = None


def snapshot(m) -> dict:
    """What lora_state keeps of a PSOFT layer besides its trainable tensors: the settings and the basis (CPU, shared)."""
    return {"cfg": dict(m.psoft_cfg), "basis": basis_cpu(m)}


@torch.no_grad()
def mirror_layout(d, s) -> None:
    """Make wrapper `d` (a mirror's destination) PSOFT-shaped like source `s` (a wrapper or a lora_state snapshot): its
    settings and rank, and the basis when it holds another one (the tag tells; the SVD never runs here)."""
    cfg = validate(getattr(s, "psoft_cfg", None) or DEFAULTS)
    if d.psoft_cfg != cfg or d.rank != s.rank or tuple(d.psoft_rot.shape) != (s.rank, s.rank):
        d.psoft_cfg, d.rank = cfg, int(s.rank)
        d.set_kind("psoft")
    src = getattr(s, "psoft_basis", None)
    if src is None and getattr(s, "psoft_A", None) is not None and s.psoft_A.numel():
        src = (s.psoft_A, s.psoft_B, getattr(s, "_psoft_tag", 0))
    if src is None or src[0].numel() == 0:  # a snapshot taken before the basis existed: keep the destination's
        return
    a, b, tag = src
    if getattr(d, "_psoft_tag", None) != tag or d.psoft_A.shape != a.shape or d.psoft_B.shape != b.shape:
        set_basis(d, a, b, tag)


def basis_cpu(m) -> tuple[torch.Tensor, torch.Tensor, int]:
    """(A, B, tag) on the CPU for lora_state, copied once per basis (the basis never changes while a run goes on)."""
    cached = getattr(m, "_psoft_basis_cpu", None)
    if cached is None or cached[2] != getattr(m, "_psoft_tag", 0):
        cached = (m.psoft_A.detach().to("cpu", copy=True), m.psoft_B.detach().to("cpu", copy=True),
                  getattr(m, "_psoft_tag", 0))
        m._psoft_basis_cpu = cached
    return cached


def drop_basis(m) -> None:
    """Free a wrapper's basis when it stops being PSOFT (lora.LoRALinear.set_kind: a mirror switched to another kind)."""
    if m.psoft_A.numel() or m.psoft_B.numel() or getattr(m, "_psoft_tag", None) is not None:
        dev = m.psoft_rot.device
        m.psoft_A, m.psoft_B = torch.empty(0, device=dev), torch.empty(0, device=dev)
        m._psoft_tag, m._psoft_basis_cpu, m._psoft_d = None, None, None


@torch.no_grad()
def compute_basis(m, device=None) -> None:
    """The SVD of one wrapper's frozen weight (dequantized when quantized), on `device` when given (moved there for
    the call and freed after), else where the weight is; A and B then live with the wrapper's trainable tensors."""
    from .lora import dense_weight

    w = dense_weight(m.base)
    if device is not None:
        w = w.to(device)
    a, b = basis(w, m.rank, m.psoft_cfg["svd"], m.psoft_cfg["niter"])
    set_basis(m, a, b)
    del w


def ensure_basis(m) -> None:
    """The lazy fallback for a forward whose basis is missing or of another rank: the SVD on the weight's own device,
    with one warning (the basis should come from prepare() or a state; a sampling model gets it by mirroring)."""
    if not _LAZY["warned"]:
        _LAZY["warned"] = True
        log.warning("PSOFT: a layer ran without its basis, so its SVD is taken now (the basis normally comes from "
                    "psoft.prepare, a training state or a mirrored model). Later layers of this model say nothing.")
    compute_basis(m)


# ---------------------------------------------------------------- run set-up


def layers(injected: dict) -> dict:
    return {n: m for n, m in injected.items() if getattr(m, "kind", None) == "psoft"}


def trainable_count(injected: dict) -> int:
    return sum(p.numel() for m in layers(injected).values() for p in m.adapter_params().values())


def prepare(injected: dict, cfg_settings: dict, device=None, resumed: bool = False) -> dict:
    """Set the PSOFT layers' settings and take their SVDs (once): right after the training model is injected. A run that
    resumes from a training state skips the SVD (the state holds the basis). Logs the start-up cost, how many layers
    the rank was clamped on, that lora_alpha does not apply, and the trainable total. Returns a summary dict."""
    psoft = layers(injected)
    if not psoft:
        return {}
    _LAZY["warned"] = False
    s = validate(cfg_settings)
    for m in psoft.values():
        m.set_psoft(s)
    ranks = sorted({m.rank for m in psoft.values()})
    clamped = {n: m.rank for n, m in psoft.items() if m.rank < m._psoft_asked}
    secs = 0.0
    if not resumed:
        t0 = time.time()
        for m in psoft.values():
            compute_basis(m, device)
        secs = time.time() - t0
        log.info("PSOFT: SVD of %d layers in %.1f s (%s, niter %d)", len(psoft), secs, s["svd"], s["niter"])
    log.info("PSOFT: %d layers, rank %s, %s, %s; %d trainable numbers (r^2 + 2r per layer; the rotation's own freedom is "
             "r(r-1)/2: %d in all)", len(psoft), "/".join(map(str, ranks[-3:])),
             "orthogonal (Cayley)" if s["orthogonal"] else "free matrix", "with magnitude vectors" if s["scales"]
             else "no magnitude vectors", trainable_count(injected), sum(m.rank * (m.rank - 1) // 2 for m in psoft.values()))
    if clamped:
        log.info("PSOFT: %d of %d layers are smaller than the rank and got rank %s (their smaller side)", len(clamped),
                 len(psoft), ", ".join(map(str, sorted(set(clamped.values())))))
    log.info("PSOFT: lora_alpha is ignored (it cancels in PSOFT: the layer's rank-r factors carry no scale)")
    return {"layers": len(psoft), "seconds": secs, "clamped": len(clamped), "trainable": trainable_count(injected)}


def trained_as(injected: dict) -> dict | None:
    """The rulztrainer_trained_as record of the PSOFT layers in `injected` (None without any)."""
    live = [m for m in layers(injected).values() if getattr(m, "trainable", True) and hasattr(m, "psoft_cfg")]
    if not live:  # (a stand-in without the settings cannot be exported either: export_state_dict says so)
        return None
    s = live[0].psoft_cfg
    return {"kind": "psoft", "rank": max(m.rank for m in live), "svd": s["svd"], "niter": s["niter"],
            "scales": s["scales"], "orthogonal": s["orthogonal"], "note": NOTE}


# ---------------------------------------------------------------- native state (resume)


def save_native(injected: dict, path) -> bool:
    """state_<step>/adapter_native.safetensors: every PSOFT layer's trainable tensors and basis in fp32, keys
    <module>.psoft_rot / .psoft_vb / .psoft_va / .psoft_A / .psoft_B. False (nothing written) without PSOFT layers."""
    from .atomic import save_safetensors

    psoft = layers(injected)
    if not psoft:
        return False
    tensors = {}
    for name, m in psoft.items():
        for part, p in m.adapter_params().items():
            tensors[f"{name}.{part}"] = p.detach().to("cpu", torch.float32).contiguous()
        if m.psoft_A.numel() == 0:
            raise ValueError(f"{name}: no PSOFT basis to save")
        tensors[f"{name}.psoft_A"] = m.psoft_A.detach().to("cpu", torch.float32).contiguous()
        tensors[f"{name}.psoft_B"] = m.psoft_B.detach().to("cpu", torch.float32).contiguous()
    save_safetensors(tensors, path, metadata={"format": "pt", "rulztrainer_trained_as": json.dumps(trained_as(injected))})
    return True


@torch.no_grad()
def load_native(injected: dict, path) -> int:
    """Load a state's adapter_native.safetensors into the PSOFT layers (no SVD). Returns the layers loaded; refuses a
    file that is missing, of other settings or shapes."""
    from pathlib import Path

    from safetensors import safe_open
    from safetensors.torch import load_file

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"This PSOFT training state has no {NATIVE_FILE} ({path.parent}): PSOFT continues only from a "
                         "state saved by a PSOFT run, which holds the rotation and the basis")
    state = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    try:
        saved = json.loads(meta.get("rulztrainer_trained_as") or "null")
    except ValueError:
        saved = None
    psoft = layers(injected)
    now = trained_as(injected)
    if not isinstance(saved, dict) or saved.get("kind") != "psoft":
        raise ValueError(f"{NATIVE_FILE} ({path.parent}) does not record the PSOFT settings it was saved with "
                         "(rulztrainer_trained_as): it is not a PSOFT training state this trainer wrote")
    if now is not None:
        differs = [k for k in ("rank", "scales", "orthogonal") if k in saved and saved[k] != now[k]]
        if differs:  # (resume_force cannot help: the saved rotation means something else with other settings)
            raise ValueError("This PSOFT training state was made with other settings (" + ", ".join(
                f"{k}: state {saved[k]}, this run {now[k]}" for k in differs) + "); resume_force cannot change "
                "that: set them as the state has them")
        adopt = {k: saved[k] for k in ("svd", "niter") if k in saved and saved[k] != now[k]}
        if adopt:  # the state's basis is used, so its SVD settings are what the files should keep saying
            for m in psoft.values():
                m.psoft_cfg = {**m.psoft_cfg, **adopt}
            log.info("PSOFT: the state's basis was made with %s; it is kept (this run's SVD settings are not used)",
                     ", ".join(f"{k} {v}" for k, v in adopt.items()))
    n = 0
    for name, m in psoft.items():
        for part, p in m.adapter_params().items():
            t = state.get(f"{name}.{part}")
            if t is None:
                raise ValueError(f"{NATIVE_FILE} has no {name}.{part}")
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"PSOFT shape mismatch for {name}.{part}: the state has {tuple(t.shape)}, this run "
                                 f"{tuple(p.shape)} (same rank, scales and targets?)")
            p.copy_(t.to(p.device, p.dtype))
        a, b = state.get(f"{name}.psoft_A"), state.get(f"{name}.psoft_B")
        if a is None or b is None:
            raise ValueError(f"{NATIVE_FILE} has no basis for {name}")
        if a.shape[0] != m.rank or a.shape[1] != m.in_features or tuple(b.shape) != (m.out_features, m.rank):
            raise ValueError(f"PSOFT basis shape mismatch for {name}: the state has A {tuple(a.shape)} and B "
                             f"{tuple(b.shape)}, this layer is {m.out_features} x {m.in_features} at rank {m.rank}")
        set_basis(m, a, b)
        n += 1
    return n
