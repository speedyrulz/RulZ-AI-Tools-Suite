"""INT8 attention for renders (`sample_int8_attention`), the kernel ComfyUI uses for MiniMax-H3-Image's int8 files.

The int8 H3 Image file carries `attn.comfy_attention.config` = {"attention": "comfy_kitchen_int8"} in every block, so
ComfyUI runs each block's attention through comfy-kitchen's `int8_attention` (NVIDIA's kernel, Apache-2.0): Q and K get
a block-Hadamard rotation and go to int8, V to int8, the softmax weights P to uint8, the softmax maths in fp32. Fizgig
measured its renders 22 dB (PSNR) from ComfyUI's without it and 27 dB with it (2048 px, same LoRA, prompt and seed).
Ported after Fizgig's fizgig/modules/int8_attention.py, with the switch on the attention modules rather than in a global
so that training steps never see it, even in the same process.

How it is wired:
  - `configure(cfg.sample_int8_attention)` stores the setting (trainer.py and probeworker.py, next to attention_backend);
  - `h3image/sampler.sample()` runs inside `sample_scope(model, device)`: when the setting is on, the model came from a
    file whose blocks ask for it (`model.comfy_int8_attention`: the names of the attention layers whose
    `comfy_attention.config` says comfy_kitchen_int8, read by h3/single_file.py), and the kernel exists for this GPU,
    exactly those h3/model.py `Attention` layers have `int8_attn` True for the length of the render, False again after.
    The token refiner's attention has no such config in the file, so it stays on normal attention, as in ComfyUI;
  - `Attention.forward` calls `attend()` only with `int8_attn` set and no gradient being taken, and runs its normal
    `sdpa()` when `attend()` returns None.

Fallbacks, each announced once and never fatal: comfy-kitchen is not installed (`pip install comfy-kitchen`; wheels
exist for Linux and Windows, CUDA builds), no kernel for this GPU (compute capability below 7.5; AMD builds use the HIP
kernel when comfy-kitchen has it), or a call raising at run time (then normal attention for the rest of the process).

torch.compile: `int8_attn` is a plain module attribute, so dynamo guards on it. Training graphs are traced with it False
and are used again after a render; a render with the setting on traces one more (no-grad) graph per shape that calls the
comfy_kitchen::int8_attention custom op. The graph itself differs, so torch's on-disk caches need no extra key (unlike
attention_backend, whose kernel choice is not visible in the graph).

`reference()` is a pure-torch version of the maths for CPU tests. It follows the kernel's recipe (rotation, int8 Q / K /
V, uint8 P, fp32 softmax) but not its exact scale granularity, so it is close to the kernel (about 1-2% relative error
against exact attention, like the kernel's ~1.6%), not bit-exact."""
from __future__ import annotations

import contextlib
import logging

import torch

log = logging.getLogger("rulztrainer")

_STATE = {"wanted": False, "fn": None, "broken": False}
_WARNED: set[str] = set()


def configure(on: bool) -> None:
    """The setting for this process (cfg.sample_int8_attention)."""
    _STATE["wanted"] = bool(on)


def wanted() -> bool:
    return bool(_STATE["wanted"])


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(msg, *args)


def _load_kernel(device):
    """comfy-kitchen's int8_attention for this device, or (None, why). Imported here, not at module import: the
    package is optional and imports CUDA code."""
    try:
        import comfy_kitchen as ck
    except Exception as e:  # noqa: BLE001  (not installed, or a build that does not import here)
        return None, f"comfy-kitchen is not available ({type(e).__name__}); pip install comfy-kitchen"
    try:
        ok = bool(ck.int8_attention_is_available(torch.device(device)))
    except Exception as e:  # noqa: BLE001
        return None, f"comfy-kitchen could not check this GPU ({type(e).__name__}: {e})"
    if not ok:
        return None, "comfy-kitchen has no INT8 attention kernel for this GPU (it needs an NVIDIA GPU of compute 7.5 or newer)"
    return ck.int8_attention, ""


def kernel_for(device):
    """The kernel function when it can run on `device`, else None (one warning per reason, per process)."""
    if _STATE["broken"]:  # a call failed earlier in this process
        return None
    fn, why = _load_kernel(device)
    if fn is None:
        _warn_once("kernel:" + why, "sample_int8_attention: %s; samples use normal attention", why)
    return fn


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
    """[B, heads, S, D] attention through the int8 kernel, or None (the caller's own attention runs): no kernel was
    set up by sample_scope, or the call failed (then the kernel is dropped for the rest of the process)."""
    fn = _STATE["fn"]
    if fn is None:
        return None
    try:
        return fn(q, k, v) if mask is None else fn(q, k, v, attn_mask=mask)
    except Exception as e:  # noqa: BLE001
        _STATE["fn"], _STATE["broken"] = None, True
        _warn_once("run", "sample_int8_attention: the INT8 attention kernel failed (%s: %s); normal attention for the "
                          "rest of this run", type(e).__name__, str(e)[:200])
        return None


def drop_after_failure(exc: BaseException) -> bool:
    """A render that ran with the kernel raised: inside a compiled block the kernel runs as part of the graph, outside
    attend()'s try, so the caller catches it here. True (the kernel is dropped for the process, the caller renders
    again with normal attention) when a kernel was in use; False (re-raise) otherwise."""
    if _STATE["fn"] is None or _STATE["broken"]:
        return False
    _STATE["fn"], _STATE["broken"] = None, True
    _warn_once("run", "sample_int8_attention: the INT8 attention kernel failed (%s: %s); normal attention for the "
                      "rest of this run", type(exc).__name__, str(exc)[:200])
    return True


def _attentions(model, names):
    """The model's attention layers named in `names` ("blocks.N.attn", the file's own list)."""
    return [m for n, m in model.named_modules()
            if hasattr(m, "int8_attn") and n in names]


@contextlib.contextmanager
def sample_scope(model, device):
    """Inside it the model's attention layers run INT8 attention (when the setting is on, the model's file asks for it
    and the kernel is there); anything else is a no-op. The layers' flags are restored on the way out."""
    if not _STATE["wanted"]:
        yield False
        return
    if not getattr(model, "comfy_int8_attention", False):
        _warn_once("nofile", "sample_int8_attention is on, but this model does not come from a file whose blocks ask "
                             "for INT8 attention (comfy_attention.config); samples use normal attention")
        yield False
        return
    fn = kernel_for(device)
    layers = _attentions(model, model.comfy_int8_attention) if fn is not None else []
    if not layers:
        yield False
        return
    was = [m.int8_attn for m in layers]
    _STATE["fn"] = fn
    for m in layers:
        m.int8_attn = True
    try:
        yield True
    finally:
        for m, w in zip(layers, was):
            m.int8_attn = w


# ---------------------------------------------------------------- pure-torch reference (CPU tests)
def _hadamard(n: int, device, dtype) -> torch.Tensor:
    h = torch.ones(1, 1, device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / (n ** 0.5)


def _quant_rows(x: torch.Tensor):
    scale = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
    return torch.round(x / scale).clamp(-127, 127), scale


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None,
              scale: float | None = None) -> torch.Tensor:
    """The kernel's recipe in plain torch on [B, heads, S, D]: head size padded to 64 / 128 / 256, Q and K rotated by an
    orthonormal Hadamard matrix (dot products unchanged) and rounded to int8 per row, V to int8 per channel, softmax in
    fp32 with P rounded to uint8 (255 at each row's maximum), output in the input dtype. A bool mask removes keys."""
    d = q.shape[-1]
    dk = 64 if d <= 64 else 128 if d <= 128 else 256
    qf, kf, vf = (torch.nn.functional.pad(t.float(), (0, dk - d)) for t in (q, k, v))
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        kf, vf = kf.repeat_interleave(rep, 1), vf.repeat_interleave(rep, 1)
    h = _hadamard(dk, q.device, torch.float32)
    qi, qs = _quant_rows(qf @ h)
    ki, ks = _quant_rows(kf @ h)
    vs = (vf.abs().amax(-2, keepdim=True) / 127.0).clamp_min(1e-12)
    vi = torch.round(vf / vs).clamp(-127, 127)
    sm = d ** -0.5 if scale is None else float(scale)
    s = (qi @ ki.transpose(-1, -2)) * qs * ks.transpose(-1, -2) * sm
    if mask is not None:
        s = s.masked_fill(~mask.to(torch.bool), float("-inf"))
    p = torch.exp(s - s.amax(-1, keepdim=True))
    den = p.sum(-1, keepdim=True)
    pq = torch.round(p * 255.0)
    out = (pq @ vi) * vs / 255.0 / den
    return out[..., :d].to(q.dtype)
