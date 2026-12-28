"""Weight formats: quantize, dequantize, byte sizes, allowed-format rules, linear ops.

Format names (see docs/CONTRACTS.md): ``bf16`` (leave the weight as stored), ``int8_convrot``,
``w6a8``, ``nvfp4``.

How ComfyUI stores them (reference: ``comfy/quant_ops.py`` QUANT_ALGOS, ``comfy/ops.py``
``_load_quantized_module``, and the WAS Quantize Model node ``modules/model/quantize.py``):

``int8_convrot``
    QUANT_ALGOS key ``int8_tensorwise`` (layout ``TensorWiseINT8Layout``) with
    ``convrot=True``. On disk, per layer ``<p>``: ``<p>.weight`` int8 ``[out, in]``,
    ``<p>.weight_scale`` float32 ``[out, 1]`` (one scale per output row), and ``<p>.comfy_quant``
    a uint8 tensor holding the JSON ``{"format": "int8_tensorwise", "convrot": true,
    "convrot_groupsize": G}``. The weight is rotated by a normalised regular Hadamard matrix in
    blocks of G input columns (G is the largest of 256, 64, 16 dividing ``in``) and then
    row-quantized. At run time ComfyUI rotates the activation the same way, quantizes it per
    row to int8, multiplies in int8 and rescales (``comfy_kitchen`` ``int8_linear``).

``w6a8``
    QUANT_ALGOS key ``w6a8_int8`` (layout ``AsymW4A8Int8Layout``), 6-bit uniform weights with no
    codebook. On disk: ``<p>.weight`` int8 ``[out, 3*in/4]`` (the 6-bit codes, packed),
    ``<p>.weight_s_rel`` float8_e4m3fn ``[out, in/32]`` (one scale per 32 weights, relative to the
    row's), ``<p>.weight_s_channel`` float32 ``[out]`` and ``<p>.comfy_quant`` =
    ``{"format": "w6a8_int8", "group_size": 32, "convrot": true, "convrot_groupsize": 256}``
    (the loader's default group size is 16, so the tag must carry it). There is no
    ``weight_scale``. The weight is rotated as for int8_convrot (blocks of 256 columns). At run
    time it is decoded to int8 and goes through int8's own kernel: float input, per-row int8
    activations.

``nvfp4``
    QUANT_ALGOS key ``nvfp4`` (layout ``TensorCoreNVFP4Layout``). On disk: ``<p>.weight`` uint8
    ``[out, in/2]`` (two E2M1 values per byte), ``<p>.weight_scale`` float8_e4m3fn block scales
    (one per 16 weights, in cuBLAS swizzled layout, shape ``[roundup(out,128),
    roundup(in/16,4)]``), ``<p>.weight_scale_2`` float32 scalar (per-tensor scale) and
    ``<p>.comfy_quant`` = ``{"format": "nvfp4"}``. At run time the activation is quantized to
    nvfp4 too (per-tensor scale = amax / (448 * 6), per-16 block scales) and the product is a
    block-scaled FP4 GEMM.

Numerics of the two linear implementations here:

``real_linear``
    ComfyUI's own path (``QuantizedTensor`` + ``torch.nn.functional.linear``) on CUDA. For
    nvfp4 the kernel needs a Blackwell GPU (SM 10+); for int8 and w6a8 SM 7.5+.
``emulated_linear``
    Pure-torch reproduction using comfy_kitchen's *eager* backend functions, on any device. int8
    is the same code the CUDA kernel is specified against (rotate, per-row quantize, int8 GEMM
    with int32 accumulation, rescale, cast); w6a8 is the eager backend's own W6A8 linear (decode to
    int8, then that int8 path). nvfp4 quantizes the activation exactly as the
    kernel does, then multiplies the dequantized fp32 operands (the hardware GEMM accumulates
    the same products in fp32 inside the tensor core, so results agree up to accumulation
    order). The CUDA kernels may differ in the last bf16 bit.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import torch

from .width_layers import W6A8, loadable_formats

BF16 = "bf16"
INT8 = "int8_convrot"
NVFP4 = "nvfp4"
ALL_FORMATS = (BF16, INT8, W6A8, NVFP4)
QUANT_FORMATS = (INT8, W6A8, NVFP4)

COMFY_FORMAT_KEY = {INT8: "int8_tensorwise", W6A8: "w6a8_int8", NVFP4: "nvfp4"}
COMFY_LAYOUT = {INT8: "TensorWiseINT8Layout", W6A8: "AsymW4A8Int8Layout", NVFP4: "TensorCoreNVFP4Layout"}

#: w6a8 as Comfy-Org's files have it: weights per group scale, and the Hadamard block size.
W6A8_GROUP = 32
W6A8_ROTATION = 256
#: The shapes w6a8 is offered for, as WAS does.
W6A8_FEWEST_ROWS = 64
W6A8_WIDEST = 17408
#: Quantized on the model's device (int8_convrot is always computed on the CPU).
DEVICE_FORMATS = (W6A8, NVFP4)

#: Hadamard block sizes an int8_convrot layer can rotate by (powers of 4), largest first.
ROTATIONS = (256, 64, 16)
SMALLEST = 1e-30

# --- which layers ComfyUI's / WAS's "like Comfy-Org" quantizer leaves alone -----------------
#: A path segment that makes the quantizer skip a layer wherever it appears
#: (copied from WAS ``COMFY_ORG_SKIPPED``).
SKIPPED_SEGMENT = re.compile(
    r"scale_shift|rope|rotary|rel_pos|pos_?embed|embedder|gate_logits|router|routing|logit|"
    r"temperature|(?:^|_)time|temb|t_emb|guidance|register|refiner_blocks|adapter|"
    r"(?:^|_)(?:final|head|proj_out|out_layer)(?:_|$)"
)
NARROWEST = 256  # narrowest side of a layer WAS quantizes
FEWEST_ROWS = 8


def roundup(value: int, multiple: int) -> int:
    return -(-int(value) // multiple) * multiple


def rotation_for(in_features: int) -> int:
    """Hadamard block size for int8_convrot, the largest of 256/64/16 dividing ``in_features``."""
    for size in ROTATIONS:
        if in_features % size == 0:
            return size
    raise ValueError(f"int8_convrot needs in_features divisible by 16, got {in_features}")


def protection_reason(name: str, shape) -> str | None:
    """Why ComfyUI's own quantizer would not quantize this layer, or ``None`` if it would.

    Mirrors WAS ``_comfy_org_quantizes``: too few rows, a side narrower than 256, a path with
    no block index, or a segment naming conditioning/embedding/head layers.
    """
    if len(shape) != 2:
        return "not a 2D weight"
    rows, cols = int(shape[0]), int(shape[1])
    if rows < FEWEST_ROWS:
        return "fewer than 8 rows"
    if min(rows, cols) < NARROWEST:
        return "narrower than 256"
    segments = name.split(".")
    if not any(s.isdigit() for s in segments[:-1]):
        return "not inside a numbered block"
    for s in segments:
        m = SKIPPED_SEGMENT.search(s)
        if m:
            return f"name segment {s!r} matches skip rule {m.group(0)!r}"
    return None


def allowed_formats(name: str, shape, *, strict: bool = True) -> list[str]:
    """Formats valid for a layer, ``bf16`` first.

    ``strict`` applies :func:`protection_reason` (layers ComfyUI / WAS never quantize stay
    bf16). Shape limits always apply: ``int8_convrot`` needs ``in`` divisible by 16;
    ``w6a8`` needs ``in`` divisible by 256 and at most 17408, and at least 64 rows (as WAS);
    ``nvfp4`` needs both dims divisible by 16 (the layout would pad otherwise; we do not
    write padded layers because the CUDA kernel's alignment rules for them are untested here).
    Layers whose width ComfyUI reads to recognise the model never get ``w6a8`` or ``nvfp4``, which
    store it narrower (:mod:`mqo.width_layers`).
    """
    out = [BF16]
    if len(shape) != 2:
        return out
    if strict and protection_reason(name, shape) is not None:
        return out
    rows, cols = int(shape[0]), int(shape[1])
    if cols % 16 == 0 and rows >= 1:
        out.append(INT8)
        if cols % W6A8_ROTATION == 0 and cols <= W6A8_WIDEST and rows >= W6A8_FEWEST_ROWS:
            out.append(W6A8)
        if rows % 16 == 0:
            out.append(NVFP4)
    return loadable_formats(name, out)


# --- on-disk layout ---------------------------------------------------------------------------
def comfy_quant_json(fmt: str, in_features: int) -> str:
    """The JSON text stored in a layer's ``comfy_quant`` tensor (WAS/ComfyUI key order)."""
    if fmt == INT8:
        return json.dumps({"format": COMFY_FORMAT_KEY[INT8], "convrot": True,
                           "convrot_groupsize": rotation_for(in_features)})
    if fmt == W6A8:
        return json.dumps({"format": COMFY_FORMAT_KEY[W6A8], "group_size": W6A8_GROUP, "convrot": True,
                           "convrot_groupsize": W6A8_ROTATION})
    if fmt == NVFP4:
        return json.dumps({"format": COMFY_FORMAT_KEY[NVFP4]})
    raise ValueError(f"no comfy_quant tag for {fmt!r}")


def comfy_quant_tensor(fmt: str, in_features: int) -> torch.Tensor:
    return torch.tensor(list(comfy_quant_json(fmt, in_features).encode("utf-8")), dtype=torch.uint8)


def output_spec(shape, fmt: str, orig_dtype: torch.dtype = torch.bfloat16):
    """The tensors one layer's weight becomes: ``[(suffix, dtype, shape), ...]``.

    Suffixes are appended to the layer name (``weight``, ``weight_scale``, ...). The shapes are
    what ``comfy_kitchen`` produces, so a file header can be written before any quantizing.
    """
    rows, cols = int(shape[0]), int(shape[1])
    if fmt == BF16:
        return [("weight", orig_dtype, (rows, cols))]
    tag = (len(comfy_quant_json(fmt, cols)),)
    if fmt == INT8:
        return [
            ("weight", torch.int8, (rows, cols)),
            ("weight_scale", torch.float32, (rows, 1)),
            ("comfy_quant", torch.uint8, tag),
        ]
    if fmt == W6A8:
        return [
            ("weight", torch.int8, (rows, cols * 3 // 4)),
            ("weight_s_rel", torch.float8_e4m3fn, (rows, cols // W6A8_GROUP)),
            ("weight_s_channel", torch.float32, (rows,)),
            ("comfy_quant", torch.uint8, tag),
        ]
    if fmt == NVFP4:
        pr, pc = roundup(rows, 16), roundup(cols, 16)
        return [
            ("weight", torch.uint8, (pr, pc // 2)),
            ("weight_scale", torch.float8_e4m3fn, (roundup(pr, 128), roundup(pc // 16, 4))),
            ("weight_scale_2", torch.float32, ()),
            ("comfy_quant", torch.uint8, tag),
        ]
    raise ValueError(f"unknown format {fmt!r}")


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def bytes_for(shape, fmt: str, orig_itemsize: int = 2) -> int:
    """Exact bytes of one layer's weight tensors on disk (weight, scales, comfy_quant tag).

    The bias and the safetensors header are not counted. ``orig_itemsize`` is the byte size of
    the model's stored dtype (2 for bf16/fp16, 4 for fp32); it only matters for ``bf16``.
    """
    total = 0
    for suffix, dtype, shp in output_spec(shape, fmt, _dtype_for_itemsize(orig_itemsize)):
        total += _numel(shp) * torch.empty((), dtype=dtype).element_size()
    return total


def _dtype_for_itemsize(n: int) -> torch.dtype:
    return {1: torch.uint8, 2: torch.bfloat16, 4: torch.float32, 8: torch.float64}[int(n)]


# --- quantized weight container ---------------------------------------------------------------
@dataclass
class QWeight:
    """One quantized weight: tensors keyed by suffix (``weight``, ``weight_scale``, ...)."""

    fmt: str
    shape: tuple  # original (out, in)
    tensors: dict = field(default_factory=dict)
    group: int = 0  # int8_convrot / w6a8 Hadamard block size

    @property
    def qdata(self) -> torch.Tensor:
        return self.tensors["weight"]

    def to(self, device) -> "QWeight":
        return QWeight(self.fmt, self.shape, {k: v.to(device) for k, v in self.tensors.items()}, self.group)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())


def _comfy():
    from . import comfy_env

    comfy_env.ensure()
    import comfy.quant_ops as quant_ops

    return quant_ops


def _eager():
    _comfy()
    from comfy_kitchen.backends.eager import quantization as eager

    return eager


def _eager_w6a8():
    _comfy()
    from comfy_kitchen.backends.eager import w4a8_int8 as eager

    return eager


def quantize_weight(weight: torch.Tensor, fmt: str, device=None) -> QWeight:
    """Quantize a 2D weight the way ComfyUI's loader expects to read it back.

    ``int8_convrot`` is computed on the CPU in float32 (rotation by comfy_kitchen's Hadamard
    blocks, row scale = row max * (1/127), round half to even), bit for bit what WAS writes.
    ``w6a8`` uses ComfyUI's ``AsymW4A8Int8Layout.quantize`` (6 bits, groups of 32, group-scale
    search) from the weight in float32 on ``device`` (default: where the weight is): on the CPU the
    search takes over ten times as long as int8's rounding, too slow for a whole model.
    ``nvfp4`` uses ComfyUI's ``TensorCoreNVFP4Layout.quantize`` with ``scale="recalculate"`` on
    ``device`` (default: where the weight is), as WAS does. Results are returned on the CPU.
    The same weight on the same device gives the same bytes.
    """
    if weight.dim() != 2:
        raise ValueError(f"expected a 2D weight, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if fmt == INT8:
        if cols % 16:
            raise ValueError(f"int8_convrot needs in_features divisible by 16, got {cols}")
        from comfy_kitchen.tensor import int8_utils

        _comfy()
        group = rotation_for(cols)
        exact = weight.detach().to("cpu", torch.float32)
        h = int8_utils._build_hadamard(group, device="cpu", dtype=torch.float32)
        exact = int8_utils._rotate_weight(exact, h, group)  # always a new tensor, so the steps below may write into it
        # abs and amax of each row's two ends only: the same result, also for NaN, without a copy of the whole weight.
        ends = torch.cat(exact.aminmax(dim=-1, keepdim=True), dim=-1)
        largest = ends.abs().amax(dim=-1, keepdim=True).clamp(min=SMALLEST)
        scale = (largest * (1.0 / 127.0)).clamp(min=SMALLEST)
        codes = exact.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
        qw = QWeight(INT8, (rows, cols), {"weight": codes, "weight_scale": scale}, group)
    elif fmt == W6A8:
        if cols % W6A8_ROTATION:
            raise ValueError(f"w6a8 needs in_features divisible by {W6A8_ROTATION}, got {cols}")
        from comfy_kitchen.tensor import QuantizedTensor

        _comfy()
        w = weight.detach()
        if device is not None:
            w = w.to(device)
        qt = QuantizedTensor.from_float(w.float(), COMFY_LAYOUT[W6A8], bits=6, group_size=W6A8_GROUP,
                                        convrot_groupsize=W6A8_ROTATION)
        state = qt.state_dict("w.weight")
        tensors = {s: state[f"w.{s}"].cpu() for s in ("weight", "weight_s_rel", "weight_s_channel")}
        qw = QWeight(W6A8, (rows, cols), tensors, W6A8_ROTATION)
    elif fmt == NVFP4:
        if cols % 16 or rows % 16:
            raise ValueError(f"nvfp4 needs both dims divisible by 16, got {rows}x{cols}")
        from comfy_kitchen.tensor import QuantizedTensor

        _comfy()
        w = weight.detach()
        if device is not None:
            w = w.to(device)
        qt = QuantizedTensor.from_float(w, COMFY_LAYOUT[NVFP4], scale="recalculate")
        state = qt.state_dict("w.weight")
        tensors = {
            "weight": state["w.weight"].cpu(),
            "weight_scale": state["w.weight_scale"].cpu(),
            "weight_scale_2": state["w.weight_scale_2"].cpu().float().reshape(()),
        }
        qw = QWeight(NVFP4, (rows, cols), tensors, 0)
    else:
        raise ValueError(f"cannot quantize to {fmt!r}")
    qw.tensors["comfy_quant"] = comfy_quant_tensor(fmt, cols)
    return qw


def dequantize(qw: QWeight, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Back to a dense ``[out, in]`` tensor (rotation undone for int8_convrot and w6a8)."""
    eager = _eager()
    if qw.fmt == INT8:
        w = eager.dequantize_int8_convrot_weight(qw.qdata, qw.tensors["weight_scale"], qw.group)
        return w.to(dtype)
    if qw.fmt == W6A8:
        w = _eager_w6a8().dequantize_w4a8_int8_weight(
            qw.qdata, qw.tensors["weight_s_rel"], qw.tensors["weight_s_channel"], group_size=W6A8_GROUP,
            convrot_groupsize=qw.group, output_dtype=torch.float32)
        return w.to(dtype)
    if qw.fmt == NVFP4:
        w = eager.dequantize_nvfp4(qw.qdata, qw.tensors["weight_scale_2"], qw.tensors["weight_scale"],
                                   torch.float32)
        return w[: qw.shape[0], : qw.shape[1]].to(dtype)
    raise ValueError(qw.fmt)


def activation_scale_nvfp4(x2d: torch.Tensor, amax=None) -> torch.Tensor:
    """The per-tensor activation scale ComfyUI picks for nvfp4 (``scale=None`` -> amax/(448*6)).

    ``amax`` overrides the amax of ``x2d`` (used when ``x2d`` is a subsample of a larger call).
    """
    _comfy()
    from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX

    a = x2d.abs().amax().float() if amax is None else torch.as_tensor(amax, dtype=torch.float32, device=x2d.device)
    return (a / (F8_E4M3_MAX * F4_E2M1_MAX)).clamp(min=SMALLEST)


def emulated_linear(x: torch.Tensor, qw: QWeight, out_dtype: torch.dtype | None = None,
                    act_amax=None, weight: torch.Tensor | None = None) -> torch.Tensor:
    """``x @ W_q.T`` with the format's numerics, including activation quantization (any device).

    ``x`` is ``[..., in]``; returns ``[..., out]`` in ``out_dtype`` (default ``x.dtype``). No bias.
    ``act_amax`` (nvfp4 only) is the amax of the full activation of the call ``x`` was sampled
    from; the dynamic per-tensor activation scale is derived from it. int8 and w6a8 ignore it (their
    activation scales are per row). ``weight`` (nvfp4 only) is ``dequantize(qw)`` on ``x``'s device,
    for a caller that multiplies by the same layer more than once.
    """
    eager = _eager()
    out_dtype = out_dtype or x.dtype
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    with torch.inference_mode():
        if qw.fmt == INT8:
            q = qw.to(x.device)
            out = eager.int8_linear(x2, q.qdata, q.tensors["weight_scale"], None, out_dtype,
                                    convrot=True, convrot_groupsize=qw.group)
        elif qw.fmt == W6A8:
            q = qw.to(x.device)
            out = _eager_w6a8().w4a8_int8_linear(
                x2, q.qdata, q.tensors["weight_s_rel"], q.tensors["weight_s_channel"], group_size=W6A8_GROUP,
                convrot_groupsize=qw.group, out_dtype=out_dtype)
        elif qw.fmt == NVFP4:
            m = x2.shape[0]
            scale = activation_scale_nvfp4(x2, act_amax)
            xq, xbs = eager.quantize_nvfp4(x2, scale, pad_16x=True)
            xd = eager.dequantize_nvfp4(xq, scale, xbs, torch.float32)[:m, : x2.shape[1]]
            wd = dequantize(qw.to(x.device)) if weight is None else weight
            out = (xd @ wd.t()).to(out_dtype)
        else:
            raise ValueError(f"no emulated linear for {qw.fmt!r}")
    return out.reshape(*lead, out.shape[-1])


def real_supported(fmt: str, device=None) -> bool:
    """Whether ComfyUI's real quantized kernel for ``fmt`` runs on this CUDA device."""
    if fmt == BF16:
        return True
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap >= ((7, 5) if fmt in (INT8, W6A8) else (10, 0))


def to_quantized_tensor(qw: QWeight, device, compute_dtype: torch.dtype = torch.bfloat16):
    """Build the ``QuantizedTensor`` ComfyUI's loader builds from the same on-disk tensors."""
    _comfy()
    from comfy_kitchen.tensor import QuantizedTensor, get_layout_class

    layout_name = COMFY_LAYOUT[qw.fmt]
    layout_cls = get_layout_class(layout_name)
    t = {k: v.to(device) for k, v in qw.tensors.items()}
    if qw.fmt == INT8:
        params = layout_cls.Params(scale=t["weight_scale"], convrot=True, convrot_groupsize=qw.group,
                                   orig_dtype=compute_dtype, orig_shape=qw.shape)
    elif qw.fmt == W6A8:
        params = layout_cls.Params(scale=t["weight_s_rel"], s_channel=t["weight_s_channel"],
                                   group_size=W6A8_GROUP, convrot_groupsize=qw.group,
                                   orig_dtype=compute_dtype, orig_shape=qw.shape)
    else:
        params = layout_cls.Params(scale=t["weight_scale_2"], block_scale=t["weight_scale"],
                                   orig_dtype=compute_dtype, orig_shape=qw.shape)
    return QuantizedTensor(t["weight"], layout_name, params)


def real_linear(x: torch.Tensor, qw: QWeight, wq=None, act_amax=None) -> torch.Tensor:
    """ComfyUI's actual quantized linear (CUDA only). ``wq`` may be a prebuilt QuantizedTensor.

    Follows ``comfy.ops`` ``MixedPrecisionOps.Linear.forward``: nvfp4 quantizes the (2D) input
    with ``QuantizedTensor.from_float`` and calls ``F.linear``; int8 and w6a8 pass the float input to
    ``F.linear`` and the kernel rotates/quantizes it per row.
    """
    if not x.is_cuda:
        raise RuntimeError("real_linear needs a CUDA tensor; use emulated_linear on the CPU")
    from comfy_kitchen.tensor import QuantizedTensor

    if wq is None:
        wq = to_quantized_tensor(qw, x.device, x.dtype)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    with torch.inference_mode():
        if qw.fmt == NVFP4:
            scale = None if act_amax is None else activation_scale_nvfp4(x2, act_amax)
            xq = QuantizedTensor.from_float(x2, COMFY_LAYOUT[NVFP4], scale=scale)
            out = torch.nn.functional.linear(xq, wq)
        else:
            out = torch.nn.functional.linear(x2, wq)
    return out.reshape(*lead, out.shape[-1])


def error_metrics(ref: torch.Tensor, out: torch.Tensor) -> dict:
    """``rel_mse`` (mean((out-ref)^2) / mean(ref^2)) and ``cosine`` over all elements, in float64.
    Both are NaN when an input has a NaN or infinite value (min / max would turn that cosine into a perfect 1)."""
    r = ref.detach().double().reshape(-1)
    o = out.detach().double().reshape(-1)
    denom = (r * r).mean().clamp(min=1e-30)
    rel = float(((o - r) ** 2).mean() / denom)
    cos = float((o * r).sum() / (o.norm() * r.norm()).clamp(min=1e-30))
    if not (math.isfinite(rel) and math.isfinite(cos)):
        return {"rel_mse": math.nan, "cosine": math.nan}
    cos = max(-1.0, min(1.0, cos))
    return {"rel_mse": rel, "cosine": cos}
