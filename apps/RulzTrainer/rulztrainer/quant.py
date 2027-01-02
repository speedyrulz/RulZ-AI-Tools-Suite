"""Weight-only quantization for frozen base weights (LoRA training keeps the base frozen).

Formats mirror ComfyUI / comfy_kitchen so quantized ComfyUI files load as-is and bf16 weights can be
quantized on load to the same layouts:

  int8          row-wise symmetric int8, fp32 scale [out, 1]            ("int8_tensorwise")
  int8_convrot  int8 after a grouped regular-Hadamard rotation (256)     ("int8_tensorwise" + convrot)
  nvfp4         fp4 e2m1 packed 2/byte, fp8 e4m3 block scales (16) in cuBLAS swizzled layout,
                fp32 per-tensor scale                                    ("nvfp4")

int8 / int8_convrot layers run W8A8 by default: the activations are quantized per token to int8 and
multiplied with the stored int8 weight by torch._int_mm (int32 accumulate), so the weight is never
dequantized in forward. Backward is exact by default ("bf16": grad_x = grad_out @ W in bf16) or int8
("int8": quantizes grad_out per token too). nvfp4 layers, CPU tensors and shapes the int8 kernel rejects
dequantize on the fly in forward and again in backward (no dequantized copy is kept between the passes).

The two elementwise passes around the int8 GEMM (per-token activation quantization, int32 -> compute-dtype
rescale) are single fused triton kernels when triton imports (triton-windows on Windows); for int8_convrot the
grouped Hadamard rotation of the activations is folded into the quantization kernel as well (tensor-core dot
against the cached H, rotated values stay in registers). Otherwise the eager PyTorch versions run (bf16 matmul
rotation, two/three-pass elementwise). The choice is made once at import (RULZ_W8A8_TRITON=0 forces eager).
The int8 backward ("int8" mode) additionally runs its GEMM + rescale as one fused triton kernel (int8 tensor-core
dot against the stored weight, scaled and stored in the grad dtype; bit-identical to torch._int_mm + rescale);
RULZ_INT8_GRAD_TRITON=0 turns off just that kernel.
The nvfp4 fp4 backward requantizes W^T straight from the stored codes in one kernel (nvfp4_weight_t, bit-identical to
dequantize -> transpose -> quantize); RULZ_NVFP4_WT_TRITON=0 turns off just that kernel.
The int8 backward kernel compiles without triton's prefetch pass on triton 3.8+ (install_prefetch_skip: the pass spills
8-bit GEMMs on RTX 30 / 40); RULZ_TRITON_PREFETCH=1 keeps it.

nvfp4 stabilizer (nvfp4_stabilizer_rank, after FourTune / SVDQuant): a bf16 / fp32 weight quantized to nvfp4 on load
can keep its top-r SVD part in bf16 beside the 4-bit codes, W = L_up @ L_down + R with only the residual R quantized
(QuantWeight.lr_up [out, r], lr_down [r, in]): the outliers the 4-bit blocks round worst sit mostly in that part. Every
reader of the weight adds it back: dequantize / dequantize_rows (low_rank=False gives R alone), requantize and
split_rows keep it beside the requantized residual, and the forward and backward add x @ L_down^T @ L_up^T and
g @ L_up @ L_down as bf16 matmuls. An nvfp4 file has no bf16 weight left to split: it loads without one.

nvfp4 fused LoRA (nvfp4_fused_lora): a plain LoRA over a native-FP4 nvfp4 layer runs as one autograd function
(_NVFP4LoRAFn): the LoRA's and the stabilizer's down projections are one matmul over [L_down; down], taken in the same
triton pass that quantizes the activations to NVFP4 (x read once for both; RULZ_NVFP4_PROJ_TRITON=0 turns off just
that kernel), and their up projections one matmul over [L_up | scale * up] added in the FP4 GEMM's epilogue together
with the bias: a triton GEMM on tl.dot_scaled (e2m1 operands, e4m3 16-blocks) that writes the [M, N] output once, the
backward's grad_x the same way on the requantized W^T (RULZ_NVFP4_GEMM_TRITON=0 turns off just that kernel: the
torch._scaled_mm GEMM then runs with the up projections as one addmm onto it). The first call of each direction checks
the triton GEMM against torch._scaled_mm and turns it off with a warning if they disagree.
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import os
import threading
import weakref
from dataclasses import dataclass

import torch
from torch import nn

from . import compiling

log = logging.getLogger("rulztrainer")
FORMATS = ("none", "int8", "int8_convrot", "nvfp4")
INT8_BACKWARDS = ("bf16", "int8")
# process-wide defaults for QuantLinear layers built without explicit values (set_int8_defaults / TrainConfig)
DEFAULT_INT8_MATMUL = True
DEFAULT_INT8_BACKWARD = "bf16"
DEFAULT_NVFP4_MATMUL = True  # nvfp4 layers multiply on FP4 tensor cores where the GPU has them (set_nvfp4_default)
NVFP4_BACKWARDS = ("bf16", "fp4")
DEFAULT_NVFP4_BACKWARD = "bf16"  # native nvfp4 layers: exact bf16 backward, or "fp4" (FP4 tensor cores, approximate)
# nvfp4_stabilizer_rank: the rank of the bf16 part kept beside the 4-bit residual of a weight quantized to nvfp4 from a
# float weight (quantize_weight; set_nvfp4_stabilizer), 0 = none
DEFAULT_NVFP4_STABILIZER_RANK = 0
STABILIZER_OVERSAMPLE = 16  # extra sketch columns of the randomized SVD (Halko et al.: 5-20 suffice)
STABILIZER_POWER_ITERS = 2  # power iterations: the sketch's error against the exact top-r SVD (see _low_rank_rows)
STABILIZER_SEED = 1405  # fixed: the same weight gets the same factors on every load (a resumed run's base is the same)
_NVFP4_FILE_NOTED = False  # the "an nvfp4 file keeps no stabilizer" note, once per set_nvfp4_stabilizer
_W8A8_WARNED = False
F4_E2M1_MAX = 6.0
F8_E4M3_MAX = 448.0
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_E2M1_LUT = torch.cat([E2M1_VALUES, -E2M1_VALUES])
_HADAMARD: dict[int, torch.Tensor] = {}


def _no_compile(fn):
    """torch.compiler.disable(fn), which loads torch.compile's code (torch._dynamo: 800 modules, 1-2 s). The WebUI
    (compiling.LAZY) reads this module only to count an adapter's weights: there, torch's own form of it that loads
    that code at the function's first call."""
    lazy = getattr(torch, "_disable_dynamo", None) if compiling.LAZY else None  # (a private name: it may go)
    return (lazy or torch.compiler.disable)(fn)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _roundup(x: int, m: int) -> int:
    return _ceil_div(x, m) * m


# ---------------------------------------------------------------- int8 (+convrot)


def hadamard(size: int) -> torch.Tensor:
    if size not in _HADAMARD:
        if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
            raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h, cur = h4, 4
        while cur < size:
            h = torch.kron(h, h4)
            cur *= 4
        _HADAMARD[size] = h / (size ** 0.5)
    return _HADAMARD[size]


_HADAMARD_DEV: dict[tuple, torch.Tensor] = {}


@_no_compile
def _build_hadamard_on(key: tuple) -> torch.Tensor:
    # built eagerly even inside a torch.compile'd block: traced, the CPU construction would put CPU ops into the
    # graph, which Inductor can only compile with a C++ compiler (MSVC on Windows)
    size, device, dtype = key
    h = _HADAMARD_DEV[key] = hadamard(size).to(device, dtype)
    return h


def hadamard_on(size: int, device, dtype) -> torch.Tensor:
    """hadamard(size) cached per device/dtype (a fresh .to(device) each call is a synchronous H2D copy)."""
    key = (size, torch.device(device), dtype)
    h = _HADAMARD_DEV.get(key)
    if h is None:
        h = _build_hadamard_on(key)
    return h


def rotate_weight(w: torch.Tensor, group: int) -> torch.Tensor:
    """W_rot = W @ H_block^T (H is symmetric, so this is also the inverse)."""
    out_f, in_f = w.shape
    h = hadamard_on(group, w.device, w.dtype)
    return (w.reshape(out_f, in_f // group, group) @ h.T).reshape(out_f, in_f)


# Quantizing a whole weight at once makes several fp32 copies of it (the float copy, the rotation, |w|, w / scale, the
# rounding): about 12-16 bytes a weight for int8 and 30 for nvfp4, so a Krea 2 feed-forward weight (16384 x 6144, 100M
# weights) took 1.2-3 GB beside the model while it loaded. The weight is quantized in row chunks instead (after
# OneTrainer's quantize_int8_tensorwise_chunked); every scale is per row (nvfp4's per-tensor one is the largest |w|,
# found in a first pass over the same chunks), so the bytes are the same. The chunks are balanced (no chunk of a few
# rows at the end): the rotation's matmul can round differently at a handful of rows (seen on the CPU below about 150
# matmul rows), and a weight that fits in one chunk runs exactly the old code.
QUANT_CHUNK_ELEMENTS = 16 * 2**20  # int8: about 3 fp32 chunk copies at a time, ~200 MB
NVFP4_CHUNK_ELEMENTS = 4 * 2**20  # nvfp4's rounding makes ~30 bytes of temporaries a weight: ~130 MB


def _row_chunks(rows: int, cols: int, elements: int) -> list[tuple[int, int]]:
    """[start, stop) row ranges of at most about `elements` weights each, balanced (sizes differ by at most one row);
    one range when the weight fits; one row per range when a single row is larger."""
    if rows <= 0:
        return []
    n = max(1, min(rows, _ceil_div(rows * cols, max(1, elements))))
    base, extra = divmod(rows, n)
    bounds = [0]
    for k in range(n):
        bounds.append(bounds[-1] + base + (k < extra))
    return list(zip(bounds, bounds[1:]))


def _quantize_int8_rows(read, rows: int, cols: int, convrot: bool, group: int,
                        device) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_int8 of the [rows, cols] weight that read(start, stop) gives a row range of (any float dtype; it is
    never written to), a row chunk at a time."""
    q = torch.empty((rows, cols), dtype=torch.int8, device=device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=device)
    for i, j in _row_chunks(rows, cols, QUANT_CHUNK_ELEMENTS):
        w = read(i, j).float()  # (the caller's own tensor when it is fp32: only read)
        if convrot:
            w = rotate_weight(w, group)
        s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
        t = w / s
        del w
        t.round_().clamp_(-128, 127)
        q[i:j] = t  # (whole numbers in the int8 range: the cast is exact)
        scale[i:j] = s
    return q, scale


def quantize_int8(w: torch.Tensor, convrot: bool, group: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_int8_rows(lambda i, j: w[i:j], w.shape[0], w.shape[1], convrot, group, w.device)


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, convrot: bool, group: int, dtype) -> torch.Tensor:
    w = q.float() * scale.float()
    if convrot:
        w = rotate_weight(w, group)
    return w.to(dtype)


# ---------------------------------------------------------------- nvfp4


def to_blocked(m: torch.Tensor) -> torch.Tensor:
    rows, cols = m.shape
    nr, nc = _ceil_div(rows, 128), _ceil_div(cols, 4)
    pr, pc = nr * 128, nc * 4
    if (rows, cols) != (pr, pc):
        padded = torch.zeros((pr, pc), device=m.device, dtype=m.dtype)
        padded[:rows, :cols] = m
        m = padded
    blocks = m.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).reshape(pr, pc)


def from_blocked(b: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    nr, nc = _ceil_div(rows, 128), _ceil_div(cols, 4)
    pr, pc = nr * 128, nc * 4
    s = b.reshape(-1, 32, 16).reshape(-1, 32, 4, 4).transpose(1, 2)
    s = s.reshape(nr, nc, 4, 32, 4).reshape(nr, nc, 128, 4).permute(0, 2, 1, 3)
    return s.reshape(pr, pc)[:rows, :cols]


def _f32_to_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values (already scaled to [-6, 6]) to e2m1 codes 0..15 (sign in bit 3)."""
    sign = (x < 0).to(torch.uint8)
    a = x.abs()
    vals = E2M1_VALUES.to(x.device)
    mids = (vals[:-1] + vals[1:]) / 2  # 0.25 0.75 1.25 1.75 2.5 3.5 5
    code = torch.bucketize(a, mids, right=False).to(torch.uint8)  # ties go to the lower code...
    # ...except round-to-nearest-even prefers an even code on exact ties
    tie = torch.isin(a, mids)
    code = torch.where(tie & (code % 2 == 1), code + 1, code)
    code = code.clamp(max=7)
    return code | (sign << 3)


def _quantize_nvfp4_rows(read, rows: int, cols: int, device, per_tensor_scale: torch.Tensor | None = None):
    """quantize_nvfp4 of the [rows, cols] weight that read(start, stop) gives a row range of (never written to), a row
    chunk at a time: the largest |w| in a first pass over the chunks, then each chunk's blocks."""
    pr, pc = _roundup(rows, 16), _roundup(cols, 16)
    chunks = _row_chunks(rows, cols, NVFP4_CHUNK_ELEMENTS)
    if per_tensor_scale is None:
        amax = None  # (the padding the weight gets below is zeros: it never raises the largest |w|)
        for i, j in chunks:
            a = read(i, j).float().abs().amax()
            amax = a if amax is None else torch.maximum(amax, a)
        per_tensor_scale = amax / (F8_E4M3_MAX * F4_E2M1_MAX)
    # an all-zero weight (a zero-initialised layer) would divide 0 by 0: every block then NaN
    per_tensor_scale = torch.as_tensor(per_tensor_scale, dtype=torch.float32, device=device).clamp(min=1e-12)
    packed = torch.empty((pr, pc // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((pr, pc // 16), dtype=torch.float8_e4m3fn, device=device)
    for i, j in chunks:
        w = read(i, j).float()
        last = j == rows and pr != rows  # the zero rows up to a multiple of 16 go with the last chunk
        if pc != cols or last:
            w = nn.functional.pad(w, (0, pc - cols, 0, pr - rows if last else 0))
        n = w.shape[0]
        x = w.reshape(n, -1, 16)
        block_scale = x.abs().amax(dim=-1) / F4_E2M1_MAX
        scaled = (block_scale / per_tensor_scale).clamp(max=F8_E4M3_MAX)
        scaled_fp8 = scaled.to(torch.float8_e4m3fn)
        total = per_tensor_scale * scaled_fp8.float()
        safe = torch.where(total == 0, torch.ones_like(total), total)
        data = (x / safe.unsqueeze(-1)).clamp(-F4_E2M1_MAX, F4_E2M1_MAX)
        data = torch.where((total == 0).unsqueeze(-1), torch.zeros_like(data), data).reshape(n, pc)
        del w, x
        codes = _f32_to_e2m1_codes(data).reshape(-1)
        packed[i:i + n] = (codes[::2] << 4 | codes[1::2]).reshape(n, pc // 2)
        scales[i:i + n] = scaled_fp8
    return packed, to_blocked(scales), per_tensor_scale


def quantize_nvfp4(w: torch.Tensor, per_tensor_scale: torch.Tensor | None = None):
    """Returns (packed uint8 [rows_p, cols_p/2], block scales fp8 swizzled, per-tensor fp32 scale)."""
    return _quantize_nvfp4_rows(lambda i, j: w[i:j], w.shape[0], w.shape[1], w.device, per_tensor_scale)


def dequantize_nvfp4(packed: torch.Tensor, block_scales: torch.Tensor, per_tensor_scale: torch.Tensor,
                     orig_shape: tuple[int, int], dtype) -> torch.Tensor:
    """The weight in `dtype`: one fused triton kernel on CUDA (codes and scales read once, `dtype` written
    directly), else the eager table lookup. Both compute value * block scale * per-tensor scale in fp32."""
    if USE_TRITON and packed.is_cuda:
        try:
            return _dequantize_nvfp4_triton(packed, block_scales, per_tensor_scale, orig_shape, dtype)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_triton("dequantize_nvfp4", e)
    return _dequantize_nvfp4_eager(packed, block_scales, per_tensor_scale, orig_shape, dtype)


def _dequantize_nvfp4_eager(packed: torch.Tensor, block_scales: torch.Tensor, per_tensor_scale: torch.Tensor,
                            orig_shape: tuple[int, int], dtype) -> torch.Tensor:
    pr, half = packed.shape
    pc = half * 2
    lut = _E2M1_LUT.to(packed.device, torch.float32)
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(pr, pc)
    vals = lut[codes.int()].reshape(pr, pc // 16, 16)
    scales = from_blocked(block_scales, pr, pc // 16).float() * per_tensor_scale.float()
    w = (vals * scales.unsqueeze(-1)).reshape(pr, pc)
    return w[: orig_shape[0], : orig_shape[1]].to(dtype)


# ---------------------------------------------------------------- nvfp4 stabilizer (top-r SVD part kept in bf16)


def _low_rank_rows(read, rows: int, cols: int, rank: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The top-`rank` part of the [rows, cols] weight that read(start, stop) gives row ranges of (never written to),
    as bf16 factors up [rows, rank] and down [rank, cols] with up @ down close to the weight's best rank-`rank`
    approximation: a randomized SVD (Halko, Martinsson & Tropp 2011: a Gaussian sketch of rank + STABILIZER_OVERSAMPLE
    columns, STABILIZER_POWER_ITERS power iterations, re-orthonormalized after each product), in fp32 on `device`. Every
    product with the weight is taken a row chunk at a time (_row_chunks, as the quantization), so beside one fp32 chunk
    only [rows or cols, rank + oversample] fp32 matrices exist; the weight is read 2 * iterations + 2 times. Both
    factors carry the square root of the singular values, so neither is far larger than the other in bf16."""
    chunks = _row_chunks(rows, cols, QUANT_CHUNK_ELEMENTS)
    rank = min(rank, rows, cols)
    width = min(rank + STABILIZER_OVERSAMPLE, rows, cols)
    gen = torch.Generator(device=device).manual_seed(STABILIZER_SEED)
    sketch = torch.randn(cols, width, generator=gen, device=device, dtype=torch.float32)

    def times(m: torch.Tensor) -> torch.Tensor:  # W @ m, [rows, width]
        out = torch.empty((rows, m.shape[1]), dtype=torch.float32, device=device)
        for i, j in chunks:
            torch.mm(read(i, j).float(), m, out=out[i:j])
        return out

    def t_times(m: torch.Tensor) -> torch.Tensor:  # W^T @ m, [cols, width]
        out = torch.zeros((cols, m.shape[1]), dtype=torch.float32, device=device)
        for i, j in chunks:
            out.addmm_(read(i, j).float().t(), m[i:j])
        return out

    q = torch.linalg.qr(times(sketch)).Q
    del sketch
    for _ in range(STABILIZER_POWER_ITERS):
        q = torch.linalg.qr(times(torch.linalg.qr(t_times(q)).Q)).Q
    u_b, sv, vh = torch.linalg.svd(t_times(q).t(), full_matrices=False)  # Q^T W = U_b S V^T, so W ~ (Q U_b) S V^T
    root = sv[:rank].sqrt()
    up = ((q @ u_b[:, :rank]) * root).to(torch.bfloat16)
    down = (root[:, None] * vh[:rank]).to(torch.bfloat16)
    return up.contiguous(), down.contiguous()


def set_nvfp4_stabilizer(rank: int) -> None:
    """nvfp4_stabilizer_rank for weights quantized to nvfp4 from here on (quantize_weight, and requantize of an int8
    weight to nvfp4): 0 off, else the rank of the bf16 part kept beside the 4-bit residual."""
    global DEFAULT_NVFP4_STABILIZER_RANK, _NVFP4_FILE_NOTED
    rank = int(rank)
    if rank < 0:
        raise ValueError("nvfp4_stabilizer_rank must be 0 (off) or more")
    DEFAULT_NVFP4_STABILIZER_RANK = rank
    _NVFP4_FILE_NOTED = False


def _note_nvfp4_file() -> None:
    """One log line when an nvfp4 file is read while a stabilizer is asked for: its bf16 weights are gone."""
    global _NVFP4_FILE_NOTED
    if DEFAULT_NVFP4_STABILIZER_RANK and not _NVFP4_FILE_NOTED:
        _NVFP4_FILE_NOTED = True
        log.info("nvfp4_stabilizer_rank %d: the file's nvfp4 weights are 4-bit already (no bf16 weight to split), so "
                 "they load without a stabilizer; it applies to weights quantized to nvfp4 on load",
                 DEFAULT_NVFP4_STABILIZER_RANK)


# ---------------------------------------------------------------- container + module


@dataclass
class QuantWeight:
    fmt: str  # int8 | int8_convrot | nvfp4
    qdata: torch.Tensor
    scale: torch.Tensor  # int8: [out,1] fp32 ; nvfp4: swizzled fp8 block scales
    scale2: torch.Tensor | None  # nvfp4 per-tensor fp32 scale
    orig_shape: tuple[int, int]
    group: int = 256
    # nvfp4 stabilizer: the weight is lr_up [out, r] @ lr_down [r, in] (bf16) + the residual the codes hold
    lr_up: torch.Tensor | None = None
    lr_down: torch.Tensor | None = None

    def __post_init__(self):
        if (self.lr_up is None) != (self.lr_down is None):
            raise ValueError("a stabilizer needs both lr_up and lr_down")
        if self.lr_up is not None and self.fmt != "nvfp4":
            raise ValueError(f"only nvfp4 weights keep a stabilizer, not {self.fmt}")

    @property
    def stabilized(self) -> bool:
        return self.lr_up is not None

    def to(self, device) -> "QuantWeight":
        """This weight with every tensor on `device` (the stabilizer's factors included)."""
        mv = (lambda t: None if t is None else t.to(device))
        return QuantWeight(self.fmt, self.qdata.to(device), self.scale.to(device), mv(self.scale2), self.orig_shape,
                           self.group, mv(self.lr_up), mv(self.lr_down))

    def dequantize(self, dtype=torch.bfloat16, low_rank: bool = True) -> torch.Tensor:
        """The weight in `dtype`; with a stabilizer, the residual plus lr_up @ lr_down summed in fp32 and rounded once
        (low_rank=False: the residual the codes hold, alone)."""
        if self.fmt in ("int8", "int8_convrot"):
            return dequantize_int8(self.qdata, self.scale, self.fmt == "int8_convrot", self.group, dtype)
        if self.lr_up is None or not low_rank:
            return dequantize_nvfp4(self.qdata, self.scale, self.scale2, self.orig_shape, dtype)
        w = dequantize_nvfp4(self.qdata, self.scale, self.scale2, self.orig_shape, torch.float32)
        return w.addmm_(self.lr_up.float(), self.lr_down.float()).to(dtype)

    def dequantize_rows(self, start: int, stop: int, dtype=torch.float32, low_rank: bool = True) -> torch.Tensor:
        """Rows start..stop of dequantize(dtype, low_rank), the same values, without dequantizing the other rows."""
        if self.fmt in ("int8", "int8_convrot"):
            return dequantize_int8(self.qdata[start:stop], self.scale[start:stop], self.fmt == "int8_convrot",
                                   self.group, dtype)
        if self.lr_up is not None and low_rank:
            w = self.dequantize_rows(start, stop, torch.float32, low_rank=False)
            return w.addmm_(self.lr_up[start:stop].float(), self.lr_down.float()).to(dtype)
        # the eager lookup's maths (fp8 block scale x per-tensor scale, then x the e2m1 value: what the kernel computes)
        # on just these rows; the swizzled block scales are unswizzled whole (1/16 byte a weight)
        pr, half = self.qdata.shape
        pc = half * 2
        packed = self.qdata[start:stop]
        n = packed.shape[0]
        lut = _E2M1_LUT.to(packed.device, torch.float32)
        codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(n, pc)
        vals = lut[codes.int()].reshape(n, pc // 16, 16)
        del codes
        scales = from_blocked(self.scale, pr, pc // 16)[start:stop].float() * self.scale2.float()
        return (vals * scales.unsqueeze(-1)).reshape(n, pc)[:, : self.orig_shape[1]].to(dtype)

    def split_rows(self, n: int) -> list["QuantWeight"]:
        """Split along out_features into n equal parts (used to unfuse qkv)."""
        if self.fmt == "nvfp4":  # (torch.chunk's parts: ceil(rows / n) rows each, the last one fewer)
            rows = self.orig_shape[0]
            size = _ceil_div(rows, n)
            return [requantize(self, "nvfp4", rows=(a, min(rows, a + size))) for a in range(0, rows, size)]
        return [QuantWeight(self.fmt, q, s, None, (q.shape[0], self.orig_shape[1]), self.group)
                for q, s in zip(self.qdata.chunk(n, 0), self.scale.chunk(n, 0))]

    def nbytes(self) -> int:
        n = self.qdata.numel() * self.qdata.element_size() + self.scale.numel() * self.scale.element_size()
        if self.lr_up is not None:
            n += self.lr_up.numel() * self.lr_up.element_size() + self.lr_down.numel() * self.lr_down.element_size()
        return n


def quantize_rows(read, rows: int, cols: int, fmt: str, group: int = 256, device=None,
                  stabilizer_rank: int = 0) -> QuantWeight:
    """quantize_weight of the [rows, cols] weight that read(start, stop) returns a row range of, a row chunk at a time
    (see QUANT_CHUNK_ELEMENTS), so the whole weight never has to exist in fp32. read's result is only read.
    stabilizer_rank (nvfp4): keep the top-r SVD part in bf16 (_low_rank_rows) and quantize only the residual."""
    if fmt == "int8" or fmt == "int8_convrot":
        convrot = fmt == "int8_convrot" and cols % group == 0
        q, s = _quantize_int8_rows(read, rows, cols, convrot, group, device)
        return QuantWeight("int8_convrot" if convrot else "int8", q, s, None, (rows, cols), group)
    if fmt == "nvfp4":
        up = down = None
        if stabilizer_rank > 0 and rows > 0 and cols > 0:
            dev = device if device is not None else read(0, 1).device
            up, down = _low_rank_rows(read, rows, cols, stabilizer_rank, dev)
            src, down_f = read, down.float()
            # the residual against the bf16 factors as stored (their rounding goes into it); out of place: an fp32
            # weight's .float() is the caller's own tensor
            read = (lambda i, j: torch.addmm(src(i, j).float(), up[i:j].float(), down_f, alpha=-1.0))
        packed, bs, s2 = _quantize_nvfp4_rows(read, rows, cols, device)
        return QuantWeight("nvfp4", packed, bs, s2, (rows, cols), lr_up=up, lr_down=down)
    raise ValueError(f"Unknown quant format {fmt}")


def quantize_weight(w: torch.Tensor, fmt: str, group: int = 256, stabilizer_rank: int | None = None) -> QuantWeight:
    """A float weight [out, in] quantized to `fmt`. stabilizer_rank (nvfp4 only): None takes set_nvfp4_stabilizer's."""
    w = w.detach()
    if stabilizer_rank is None:
        stabilizer_rank = DEFAULT_NVFP4_STABILIZER_RANK if fmt == "nvfp4" else 0
    return quantize_rows(lambda i, j: w[i:j], w.shape[0], w.shape[1], fmt, group, w.device, stabilizer_rank)


def requantize(qw: QuantWeight, fmt: str, group: int = 256, rows: tuple[int, int] | None = None,
               cols: int | None = None) -> QuantWeight:
    """quantize_weight(qw.dequantize(torch.float32)[r0:r1, :cols], fmt, group), the same bytes, with each row chunk
    dequantized only as it is quantized: a format change on load (int8 file -> nvfp4, say) or a cut of a quantized
    weight never holds the whole weight in fp32. rows: (r0, r1), default all; cols: the first `cols` columns.
    A stabilized nvfp4 weight kept nvfp4 keeps its factors (cut the same way) and requantizes its residual alone; to
    another format its whole weight is quantized. An int8 weight made nvfp4 gets set_nvfp4_stabilizer's stabilizer
    (its int8 values are within half a step of the float weight); an nvfp4 weight never gets a new one."""
    r0, r1 = rows if rows is not None else (0, qw.orig_shape[0])
    c = qw.orig_shape[1] if cols is None else cols
    if qw.stabilized and fmt == "nvfp4":
        out = quantize_rows(lambda i, j: qw.dequantize_rows(r0 + i, r0 + j, low_rank=False)[:, :c], r1 - r0, c,
                            fmt, group, qw.qdata.device)
        out.lr_up, out.lr_down = qw.lr_up[r0:r1].contiguous(), qw.lr_down[:, :c].contiguous()
        return out
    rank = DEFAULT_NVFP4_STABILIZER_RANK if fmt == "nvfp4" and qw.fmt != "nvfp4" else 0
    return quantize_rows(lambda i, j: qw.dequantize_rows(r0 + i, r0 + j)[:, :c], r1 - r0, c, fmt, group,
                         qw.qdata.device, rank)


def can_quantize(w: torch.Tensor, fmt: str, min_dim: int = 1024) -> bool:
    if w.ndim != 2 or min(w.shape) < min_dim:
        return False
    if fmt == "nvfp4":
        return True  # padding handles non-multiples of 16
    return True


# ---------------------------------------------------------------- W8A8 (int8 activations x int8 weight)


def set_int8_defaults(int8_matmul: bool, int8_backward: str = "bf16") -> None:
    """Defaults for QuantLinear layers created afterwards (the trainer sets them from TrainConfig)."""
    global DEFAULT_INT8_MATMUL, DEFAULT_INT8_BACKWARD
    if int8_backward not in INT8_BACKWARDS:
        raise ValueError(f"int8_backward must be one of {INT8_BACKWARDS}, got {int8_backward!r}")
    DEFAULT_INT8_MATMUL = bool(int8_matmul)
    DEFAULT_INT8_BACKWARD = int8_backward


def set_nvfp4_default(native: bool, backward: str = "bf16") -> None:
    """Defaults for nvfp4 QuantLinear layers created afterwards: native FP4 matmul (where supported) or dequantize,
    and the native layers' backward (bf16 exact | fp4)."""
    global DEFAULT_NVFP4_MATMUL, DEFAULT_NVFP4_BACKWARD
    if backward not in NVFP4_BACKWARDS:
        raise ValueError(f"nvfp4_backward must be one of {NVFP4_BACKWARDS}, got {backward!r}")
    DEFAULT_NVFP4_MATMUL = bool(native)
    DEFAULT_NVFP4_BACKWARD = backward


def configure_nvfp4(model: nn.Module, native: bool, backward: str = "bf16", cache: bool | None = None) -> int:
    """Set native FP4 matmul and its backward on every nvfp4 QuantLinear in `model`; `cache` (nvfp4_backward_cache:
    keep each layer's requantized W^T for the fp4 backward) only when given, so a race turn that sets the backward
    leaves it as the run set it. Returns the number of nvfp4 layers."""
    if backward not in NVFP4_BACKWARDS:
        raise ValueError(f"nvfp4_backward must be one of {NVFP4_BACKWARDS}, got {backward!r}")
    n = 0
    for m in model.modules():
        if isinstance(m, QuantLinear) and m.fmt == "nvfp4":
            m.nvfp4_matmul = bool(native)
            m.nvfp4_backward = backward
            if cache is not None:
                m.nvfp4_backward_cache = bool(cache)
            n += 1
    return n


def configure_int8(model: nn.Module, int8_matmul: bool, int8_backward: str = "bf16") -> int:
    """Set the W8A8 options on every QuantLinear in `model`. Returns the number of layers touched."""
    if int8_backward not in INT8_BACKWARDS:
        raise ValueError(f"int8_backward must be one of {INT8_BACKWARDS}, got {int8_backward!r}")
    n = 0
    for m in model.modules():
        if isinstance(m, QuantLinear):
            m.int8_matmul = bool(int8_matmul)
            m.int8_backward = int8_backward
            n += 1
    return n


def rotate_act(x: torch.Tensor, group: int) -> torch.Tensor:
    """Apply the grouped Hadamard to a [tokens, K] tensor: x @ H_block (same op as rotate_weight; self-inverse)."""
    return rotate_weight(x, group)


_ROUND_MAGIC = 1.5 * 2 ** 23  # adding it to an fp32 |v| < 2^22 rounds v to an integer held in the low mantissa bits
_MAGIC_CACHE: dict[torch.device, torch.Tensor] = {}


def _magic(device) -> torch.Tensor:
    t = _MAGIC_CACHE.get(device)
    if t is None:
        t = _MAGIC_CACHE[device] = torch.tensor(_ROUND_MAGIC, dtype=torch.float32, device=device)
    return t


def _quantize_act_int8_eager(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 of a [M, K] float tensor: returns (int8 [M, K], fp32 scale [M, 1]).

    Two memory passes instead of five: the row amax is a fused inf-norm, and round(x / scale) is done by
    addcmul(magic, x, 1/scale) in fp32 (round-to-nearest-even into the mantissa) followed by a cast whose
    low byte is the two's-complement value. Values are bounded by 127 by construction, so no clamp is needed.
    The floor under amax only keeps an all-zero row from dividing by zero. It is far below any real value (127 / 1e-30
    is still finite in fp32) because the int8 backward quantizes gradients here, and a mean over a large clip makes them
    tiny: at the 1e-12 this was, a token whose amax was under it lost int8 levels, and under 4e-15 its whole gradient.
    """
    amax = torch.linalg.vector_norm(x, ord=float("inf"), dim=1, keepdim=True, dtype=torch.float32).clamp_(min=1e-30)
    scale = amax / 127.0
    v = torch.addcmul(_magic(x.device), x, 127.0 / amax)  # fp32: magic + round(x / scale)
    q = v.view(torch.int32).to(torch.int8)
    return q, scale


def _rescale_eager(y_i32: torch.Tensor, row_scale: torch.Tensor, col_scale: torch.Tensor | None, dtype) -> torch.Tensor:
    """(y_i32 * row_scale[M,1] * col_scale[1,N]) -> dtype, with the int32 tensor read exactly once."""
    out = torch.empty(y_i32.shape, dtype=dtype, device=y_i32.device)
    torch.mul(y_i32, row_scale, out=out)  # fp32 product, stored as `dtype`
    if col_scale is not None:
        out.mul_(col_scale)
    return out


def _hadamard_sub(group: int) -> int | None:
    """sqrt(group) when hadamard(group) == kron(hadamard(sub), hadamard(sub)) with a tensor-core sized sub (>= 16)."""
    sub = math.isqrt(group)
    if sub * sub != group or sub < 16 or (sub & (sub - 1)) or math.log(sub, 4) % 1:
        return None
    return sub


# ---- fused triton kernels (one memory pass each); the eager versions above are the fallback

HAS_TRITON = False
if os.environ.get("RULZ_W8A8_TRITON", "1") != "0":
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice as _libdevice
        HAS_TRITON = True
    except Exception as _e:  # noqa: BLE001  (not installed, or a broken wheel for this torch)
        log.debug("triton unavailable (%s: %s); W8A8 uses eager elementwise kernels", type(_e).__name__, _e)
USE_TRITON = HAS_TRITON  # flipped off on the first launch failure (see _disable_triton)
# The fused int8 backward GEMM has its own switch, so a failure there leaves the proven kernels on.
USE_TRITON_INT8_GRAD = HAS_TRITON and os.environ.get("RULZ_INT8_GRAD_TRITON", "1") != "0"
# Whether that GEMM reads a k-major copy of the weight (int8_grad_k_major): auto (RTX 30 / 40 at enough tokens), 1, 0.
INT8_GRAD_KMAJOR = os.environ.get("RULZ_INT8_GRAD_KMAJOR", "auto").strip().lower() or "auto"
INT8_GRAD_KMAJOR_MIN_M = 1536  # OneTrainer's threshold (Ada); below it the copy's 2*N*K bytes of traffic cost more
USE_INT8_GRAD_KMAJOR = True  # flipped off on the first failure of the copy or the k-major launch
# fused_lora's epilogues (a LoRA added inside the W8A8 rescale and int8 backward kernels) have their own switch too
USE_TRITON_LORA = HAS_TRITON and os.environ.get("RULZ_FUSED_LORA_TRITON", "1") != "0"
# triton's interpreter runs the kernels on CPU tensors (the tests' way to check them without a GPU): fused_lora's
# kernels then take CPU tensors; the older kernels keep their CUDA-only dispatch
_TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

if HAS_TRITON:

    @triton.jit
    def _quant_act_kernel(x_ptr, q_ptr, s_ptr, K, stride_xm, stride_qm,
                          SINGLE_TILE: tl.constexpr, BLOCK_K: tl.constexpr):
        """One program per token row: amax -> fp32 scale -> round-to-nearest-even(x * 127 / amax) -> int8."""
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_xm
        q_row = q_ptr + row * stride_qm
        offs = tl.arange(0, BLOCK_K)
        if SINGLE_TILE:  # whole row in registers: read HBM once
            mask = offs < K
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-30)  # the floor: see _quantize_act_int8_eager
            inv = _libdevice.div_rn(127.0, amax)
            q = _libdevice.float2int_rn(x * inv).to(tl.int8)
            tl.store(q_row + offs, q, mask=mask)
        else:  # long rows: amax pass, then quantize pass (second read hits L2)
            amax = tl.zeros([BLOCK_K], dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                mask = (k0 + offs) < K
                x = tl.load(x_row + k0 + offs, mask=mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.abs(x))
            amax = tl.maximum(tl.max(amax, axis=0), 1e-30)
            inv = _libdevice.div_rn(127.0, amax)
            for k0 in range(0, K, BLOCK_K):
                mask = (k0 + offs) < K
                x = tl.load(x_row + k0 + offs, mask=mask, other=0.0).to(tl.float32)
                q = _libdevice.float2int_rn(x * inv).to(tl.int8)
                tl.store(q_row + k0 + offs, q, mask=mask)
        tl.store(s_ptr + row, amax * (1.0 / 127.0))  # torch computes `amax / 127.0` as this reciprocal multiply

    @triton.jit
    def _rescale_kernel(y_ptr, rs_ptr, cs_ptr, out_ptr, N, stride_ym, stride_om,
                        HAS_COL: tl.constexpr, BLOCK_N: tl.constexpr):
        """out[m, n] = y_i32[m, n] * row_scale[m] (* col_scale[n]) computed in fp32, stored as out's dtype."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N
        y = tl.load(y_ptr + row * stride_ym + offs, mask=mask, other=0).to(tl.float32)
        v = y * tl.load(rs_ptr + row)
        if HAS_COL:
            v = v * tl.load(cs_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + row * stride_om + offs, v.to(out_ptr.dtype.element_ty), mask=mask)

    class _on_device:
        """Triton launches on the current CUDA device; switch only when the tensor lives elsewhere."""

        def __init__(self, device: torch.device):
            self.ctx = None
            if device.index is not None and device.index != torch.cuda.current_device():
                self.ctx = torch.cuda.device(device.index)

        def __enter__(self):
            if self.ctx is not None:
                self.ctx.__enter__()

        def __exit__(self, *a):
            if self.ctx is not None:
                self.ctx.__exit__(*a)

    _QUANT_MAX_TILE = 8192  # rows up to this many columns are quantized from registers in one HBM read

    # The launch wrappers are opaque to torch.compile (graph break around them, run eagerly): Dynamo's tracing of a
    # triton launch with dynamic shapes fails (torch 2.14: "SymNodeVariable has no attribute value"), and a failure
    # there would switch USE_TRITON off for the whole process.
    @_no_compile
    def _quantize_act_int8_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.stride(1) != 1:
            x = x.contiguous()
        m, k = x.shape
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        if m == 0:
            return q, scale
        block = min(triton.next_power_of_2(max(k, 16)), _QUANT_MAX_TILE)
        with _on_device(x.device):
            _quant_act_kernel[(m,)](x, q, scale, k, x.stride(0), q.stride(0),
                                    SINGLE_TILE=k <= block, BLOCK_K=block, num_warps=8 if block >= 2048 else 4)
        return q, scale

    @_no_compile
    def _rescale_triton(y_i32: torch.Tensor, row_scale: torch.Tensor, col_scale: torch.Tensor | None,
                        dtype) -> torch.Tensor:
        if y_i32.stride(1) != 1:
            y_i32 = y_i32.contiguous()
        m, n = y_i32.shape
        out = torch.empty((m, n), dtype=dtype, device=y_i32.device)
        if m == 0 or n == 0:
            return out
        rs = row_scale.reshape(-1)
        if rs.numel() != m or rs.dtype != torch.float32:
            raise ValueError(f"row_scale must hold {m} fp32 values, got {tuple(row_scale.shape)} {row_scale.dtype}")
        rs = rs.contiguous()
        if col_scale is not None:
            cs = col_scale.reshape(-1)
            if cs.numel() != n:
                raise ValueError(f"col_scale must hold {n} values, got {tuple(col_scale.shape)}")
            cs = cs.contiguous().float()
        else:
            cs = rs  # unused placeholder (HAS_COL=False)
        block = min(triton.next_power_of_2(n), 1024)
        with _on_device(y_i32.device):
            _rescale_kernel[(m, _ceil_div(n, block))](y_i32, rs, cs, out, n, y_i32.stride(0), out.stride(0),
                                                      HAS_COL=col_scale is not None, BLOCK_N=block,
                                                      num_warps=4)
        return out

    @triton.jit
    def _lora_acc(acc, a_ptr, b_ptr, rows, cols, M, N, R, sam, sbr, sbc,
                  BLOCK_R: tl.constexpr, R_TILES: tl.constexpr):
        """acc[rows, cols] += a[rows, :R] @ b[:R, cols], input dtype on the tensor cores, fp32 accumulate: a LoRA's
        low-rank term added to a GEMM tile before its one rounding (fused_lora). a is [M, R] with unit stride along
        R; b is read through (sbr, sbc), so a row-major [N, R] up weight is read as up^T without a copy."""
        for r0 in tl.static_range(R_TILES):
            r = r0 * BLOCK_R + tl.arange(0, BLOCK_R)
            a = tl.load(a_ptr + rows[:, None] * sam + r[None, :], mask=(rows[:, None] < M) & (r[None, :] < R),
                        other=0.0)
            b = tl.load(b_ptr + r[:, None] * sbr + cols[None, :] * sbc, mask=(r[:, None] < R) & (cols[None, :] < N),
                        other=0.0)
            acc = tl.dot(a, b, acc)
        return acc

    @triton.jit
    def _rescale_lora_kernel(y_ptr, rs_ptr, cs_ptr, b_ptr, hd_ptr, up_ptr, out_ptr, M, N, R, lora_scale,
                             sym, som, shd, sur, sun, HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                             BLOCK_R: tl.constexpr, R_TILES: tl.constexpr):
        """out = y_i32 * rs[m] * cs[n] (+ bias[n]) + lora_scale * (hd @ up^T): the W8A8 rescale with a LoRA's up
        projection in the same pass, all in fp32 and stored with one rounding (fused_lora)."""
        rm = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        y = tl.load(y_ptr + rm[:, None] * sym + rn[None, :], mask=mask, other=0).to(tl.float32)
        v = y * tl.load(rs_ptr + rm, mask=rm < M, other=0.0)[:, None]  # (y * rs) * cs, as _rescale_kernel
        v = v * tl.load(cs_ptr + rn, mask=rn < N, other=0.0)[None, :]
        if HAS_BIAS:
            v = v + tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        lora = _lora_acc(tl.zeros((BM, BN), dtype=tl.float32), hd_ptr, up_ptr, rm, rn, M, N, R, shd, sur, sun,
                         BLOCK_R, R_TILES)
        v = v + lora * lora_scale
        tl.store(out_ptr + rm[:, None] * som + rn[None, :], v.to(out_ptr.dtype.element_ty), mask=mask)

    @_no_compile
    def _rescale_lora_triton(y_i32: torch.Tensor, row_scale: torch.Tensor, col_scale: torch.Tensor,
                             bias: torch.Tensor | None, hd: torch.Tensor, up: torch.Tensor, lora_scale: float,
                             dtype) -> torch.Tensor:
        """_rescale(y_i32, row_scale, col_scale) (+ bias) + lora_scale * hd [M, R] @ up [N, R]^T as one kernel."""
        if y_i32.stride(1) != 1:
            y_i32 = y_i32.contiguous()
        m, n = y_i32.shape
        r = hd.shape[1]
        if hd.shape[0] != m or tuple(up.shape) != (n, r) or hd.dtype != up.dtype:
            raise ValueError(f"LoRA must be hd [{m}, R] and up [{n}, R] of one dtype, got {tuple(hd.shape)} "
                             f"{hd.dtype} and {tuple(up.shape)} {up.dtype}")
        out = torch.empty((m, n), dtype=dtype, device=y_i32.device)
        if m == 0 or n == 0:
            return out
        rs = row_scale.reshape(-1)
        if rs.numel() != m or rs.dtype != torch.float32:
            raise ValueError(f"row_scale must hold {m} fp32 values, got {tuple(row_scale.shape)} {row_scale.dtype}")
        rs = rs.contiguous()
        cs = col_scale.reshape(-1)
        if cs.numel() != n:
            raise ValueError(f"col_scale must hold {n} values, got {tuple(col_scale.shape)}")
        cs = cs.contiguous().float()
        if bias is not None and bias.numel() != n:
            raise ValueError(f"bias must hold {n} values, got {tuple(bias.shape)}")
        b = bias.reshape(-1).contiguous() if bias is not None else cs  # (cs: unused placeholder, HAS_BIAS=False)
        if hd.stride(1) != 1:
            hd = hd.contiguous()
        block_r, tiles = _lora_tiles(r)
        bm, bn = _RESCALE_LORA_TILE
        with _on_device(y_i32.device):
            _rescale_lora_kernel[(_ceil_div(m, bm), _ceil_div(n, bn))](
                y_i32, rs, cs, b, hd, up, out, m, n, r, float(lora_scale), y_i32.stride(0), out.stride(0),
                hd.stride(0), up.stride(1), up.stride(0), HAS_BIAS=bias is not None, BM=bm, BN=bn,
                BLOCK_R=block_r, R_TILES=tiles, num_warps=4)
        return out

    def _int8_grad_configs():
        out = []
        for bm, bk, bn, w, s in [(128, 128, 64, 8, 3), (128, 128, 32, 4, 4), (128, 256, 64, 8, 3),
                                 (256, 128, 64, 8, 3), (64, 128, 64, 4, 4), (128, 64, 64, 4, 4),
                                 (64, 256, 32, 4, 4), (128, 128, 128, 8, 2)]:
            out.append(triton.Config({"BM": bm, "BK": bk, "BN": bn, "GROUP_M": 8}, num_warps=w, num_stages=s))
        # K3 sweep (scripts/bench_i8_grad.py, RTX 5090, 2026-12-02): the best config per Krea 2 shape would cut one
        # 1 MP step's grad_x GEMMs 216.7 -> 203.3 ms (~1% of a step), measured through raw launches, not through
        # autotune; not added, since every extra config costs autotune time at the start of each run
        return out

    # Keyed on a power-of-two bucket of M (M_KEY), not on M: training sees many token counts and must not re-tune
    # for each. The kernel itself is correct for any M whatever config is picked. sqk tells the two layouts of q apart
    # (1: the stored [N, K] weight; N: its k-major [K, N] copy), so each layout gets its own pick; fused_lora's rank
    # tiling is in the key too (a LoRA epilogue's rank changes which tile shape is fastest).
    @triton.autotune(configs=_int8_grad_configs(), key=["M_KEY", "N", "K", "sqk", "BLOCK_R", "R_TILES"])
    @triton.jit
    def _i8_grad_mm_kernel(g_ptr, q_ptr, gs_ptr, o_ptr, M, N, K, M_KEY, sgm, sqn, sqk, som,
                           BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr,
                           NO_PREFETCH: tl.constexpr,
                           xd_ptr=None, dn_ptr=None, R=None, sxd=None, sdn=None,
                           BLOCK_R: tl.constexpr = None, R_TILES: tl.constexpr = None):
        """o[M, K] = (g8[M, N] @ q[N, K]) (int32 accumulate) * gs[M], stored as o's dtype; with xd_ptr (fused_lora)
        + xd[M, R] @ dn[R, K] before the one rounding (without it, None specializes that epilogue away). q is read
        through its two strides: the stored weight (sqk 1, n-major for the int8 MMA) or its transposed copy (sqn 1,
        k-major). NO_PREFETCH is not read here: it is INT8_GRAD_NO_PREFETCH at launch, so a kernel compiled with
        triton's prefetch pass and one compiled without it get different cache keys (see install_prefetch_skip)."""
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BM)
        num_k = tl.cdiv(K, BK)
        group = GROUP_M * num_k
        gid = pid // group
        first_m = gid * GROUP_M
        size_m = tl.minimum(num_m - first_m, GROUP_M)
        pm = first_m + (pid % group) % size_m
        pk = (pid % group) // size_m
        rm = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        rk = pk * BK + tl.arange(0, BK)
        rn = tl.arange(0, BN)
        acc = tl.zeros((BM, BK), dtype=tl.int32)
        for n0 in range(0, N, BN):
            n = n0 + rn
            g = tl.load(g_ptr + rm[:, None] * sgm + n[None, :], mask=(rm[:, None] < M) & (n[None, :] < N), other=0)
            q = tl.load(q_ptr + n[:, None].to(tl.int64) * sqn + rk[None, :].to(tl.int64) * sqk,
                        mask=(n[:, None] < N) & (rk[None, :] < K), other=0)
            acc = tl.dot(g, q, acc, out_dtype=tl.int32)
        gs = tl.load(gs_ptr + rm, mask=rm < M, other=0.0)
        out = acc.to(tl.float32) * gs[:, None]
        if xd_ptr is not None:
            out = _lora_acc(out, xd_ptr, dn_ptr, rm, rk, M, K, R, sxd, sdn, 1, BLOCK_R, R_TILES)
        tl.store(o_ptr + rm[:, None] * som + rk[None, :], out.to(o_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rk[None, :] < K))

    @_no_compile
    def _int8_grad_mm_triton(g_i8: torch.Tensor, g_scale: torch.Tensor, qdata: torch.Tensor, dtype,
                             k_major: bool | None = None,
                             lora: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """(g_i8 [M, N] @ qdata [N, K]) in int32, times g_scale [M, 1], as one kernel; returns [M, K] in `dtype`.
        k_major: read a transposed [K, N] copy of qdata (made per call) instead of qdata itself; None decides by the
        GPU and M (int8_grad_k_major). Both layouts give the same bytes (the int32 sums are exact).
        `lora` = (xd [M, R], dn [R, K]) of one float dtype adds xd @ dn in the same kernel (fused_lora)."""
        if g_i8.stride(1) != 1:
            g_i8 = g_i8.contiguous()
        if qdata.stride(1) != 1:
            qdata = qdata.contiguous()
        m, n = g_i8.shape
        k = qdata.shape[1]
        if qdata.shape[0] != n:
            raise ValueError(f"qdata must be [{n}, K], got {tuple(qdata.shape)}")
        out = torch.empty((m, k), dtype=dtype, device=g_i8.device)
        if m == 0 or k == 0:
            return out
        gs = g_scale.reshape(-1)
        if gs.numel() != m or gs.dtype != torch.float32:
            raise ValueError(f"g_scale must hold {m} fp32 values, got {tuple(g_scale.shape)} {g_scale.dtype}")
        gs = gs.contiguous()
        lora_kw = {}
        if lora is not None:
            xd, dn = lora
            r = xd.shape[1]
            if xd.shape[0] != m or tuple(dn.shape) != (r, k) or xd.dtype != dn.dtype:
                raise ValueError(f"LoRA must be xd [{m}, R] and dn [R, {k}] of one dtype, got {tuple(xd.shape)} "
                                 f"{xd.dtype} and {tuple(dn.shape)} {dn.dtype}")
            xd, dn = (t if t.stride(1) == 1 else t.contiguous() for t in (xd, dn))
            block_r, tiles = _lora_tiles(r)
            lora_kw = dict(xd_ptr=xd, dn_ptr=dn, R=r, sxd=xd.stride(0), sdn=dn.stride(0), BLOCK_R=block_r,
                           R_TILES=tiles)
        if k_major is None:
            k_major = int8_grad_k_major(m, g_i8.device)
        kmajor_error = None
        if k_major and n > 0:
            try:
                q_t = _transpose_i8_triton(qdata)  # [K, N], freed when this call returns
                return _int8_grad_mm_launch(g_i8, gs, q_t, out, m, n, k, 1, q_t.stride(0), **lora_kw)
            except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                raise
            except Exception as e:  # noqa: BLE001
                kmajor_error = e
        out = _int8_grad_mm_launch(g_i8, gs, qdata, out, m, n, k, qdata.stride(0), 1, **lora_kw)
        if kmajor_error is not None:
            # blamed on the copy only once the stored order ran: when both fail (a LoRA epilogue, say) the error is
            # not the copy's, goes to the caller's own fallback and the k-major copy stays on
            _disable_int8_grad_kmajor(kmajor_error)  # this call and the rest of the run read the weight as stored
        return out

    def _int8_grad_mm_launch(g_i8, gs, q, out, m, n, k, sqn, sqk, **lora_kw) -> torch.Tensor:
        with _on_device(g_i8.device):
            grid = lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(k, meta["BK"]),)  # noqa: E731
            _i8_grad_mm_kernel[grid](g_i8, q, gs, out, m, n, k, triton.next_power_of_2(m),
                                     g_i8.stride(0), sqn, sqk, out.stride(0), NO_PREFETCH=INT8_GRAD_NO_PREFETCH,
                                     **lora_kw)
        return out

    # The int8 MMA wants its B operand contiguous along the reduction (k-major). The stored weight is [N, K] with K
    # contiguous, and the backward reduces over N, so the grad GEMM reads it n-major; GPUs without an 8-bit transposing
    # ldmatrix (Ampere, Ada) then reorder bytes in the main loop, which OneTrainer measured about 30% slower on an RTX
    # 4070 Ti SUPER. A tiled copy through shared memory reads and writes whole 32-byte sectors (128-byte source rows,
    # 64-byte destination rows), where torch's .t().contiguous() reads one byte per row of the source in every warp.
    _T8_ROWS, _T8_COLS = 64, 128

    @triton.jit
    def _transpose_i8_kernel(src_ptr, dst_ptr, R, C, s_src, s_dst, BR: tl.constexpr, BC: tl.constexpr):
        """dst[C, R] = src[R, C]^T for one-byte elements, one BR x BC tile per program."""
        rr = tl.program_id(0) * BR + tl.arange(0, BR)
        cc = tl.program_id(1) * BC + tl.arange(0, BC)
        tile = tl.load(src_ptr + rr[:, None].to(tl.int64) * s_src + cc[None, :],
                       mask=(rr[:, None] < R) & (cc[None, :] < C))
        tl.store(dst_ptr + cc[:, None].to(tl.int64) * s_dst + rr[None, :], tl.trans(tile),
                 mask=(cc[:, None] < C) & (rr[None, :] < R))

    @_no_compile
    def _transpose_i8_triton(src: torch.Tensor, rows: int = _T8_ROWS, cols: int = _T8_COLS,
                             num_warps: int = 4) -> torch.Tensor:
        """src [R, C] (contiguous along C, any one-byte dtype) -> a new contiguous [C, R] tensor."""
        if src.stride(1) != 1:
            src = src.contiguous()
        r, c = src.shape
        dst = torch.empty((c, r), dtype=src.dtype, device=src.device)
        if r and c:
            with _on_device(src.device):
                _transpose_i8_kernel[(triton.cdiv(r, rows), triton.cdiv(c, cols))](
                    src, dst, r, c, src.stride(0), dst.stride(0), BR=rows, BC=cols, num_warps=num_warps)
        return dst

    @triton.jit
    def _rot_quant_act_kernel(x_ptr, h_ptr, q_ptr, s_ptr, M, K, stride_xm, stride_qm,
                              ROWS: tl.constexpr, SUB: tl.constexpr):
        """Grouped Hadamard rotation (group SUB*SUB) + per-token int8 quantization of ROWS token rows per program.

        H_group = kron(H_sub, H_sub), so a group of a row viewed as the SUB x SUB matrix X rotates as H_sub @ X @ H_sub:
        two batched tensor-core dots against the tiny H_sub (bf16/fp16, entries +-1/sqrt(SUB), exact) instead of one
        against the full group-sized H (which would re-read 128 KB per group). The first dot's fp32 result is split
        into a hi + lo pair of input-dtype values for the second (about 16 mantissa bits), so the rotated values
        carry fp32-like precision. Pass 1 takes the row amax of the rotated values, pass 2 recomputes the rotation
        (x comes back from L2) and rounds to int8: the rotated activations only ever live in registers.
        """
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * ROWS + tl.arange(0, ROWS)
        row_mask = rows < M
        i = tl.arange(0, SUB)
        idx3 = i[None, :, None] * SUB + i[None, None, :]  # [1, SUB, SUB] offsets inside a group
        mask3 = row_mask[:, None, None]
        # H_sub replicated over the batch dim (stride 0): the same 2*SUB*SUB bytes for every row, L1-resident
        hb = tl.load(h_ptr + tl.zeros([ROWS, 1, 1], dtype=tl.int32) + idx3)
        x_rows = x_ptr + rows[:, None, None] * stride_xm + idx3
        in_dt = x_ptr.dtype.element_ty
        amax = tl.zeros([ROWS], dtype=tl.float32)
        for g in range(0, K, SUB * SUB):
            xt = tl.load(x_rows + g, mask=mask3, other=0.0)
            t = tl.dot(xt, hb)  # X @ H_sub, fp32
            t_hi = t.to(in_dt)
            t_lo = (t - t_hi.to(tl.float32)).to(in_dt)
            y = tl.dot(hb, t_lo, tl.dot(hb, t_hi))  # H_sub @ (X @ H_sub)
            amax = tl.maximum(amax, tl.max(tl.max(tl.abs(y), axis=2), axis=1))
        amax = tl.maximum(amax, 1e-12)
        inv = _libdevice.div_rn(127.0, amax)
        q_rows = q_ptr + rows[:, None, None] * stride_qm + idx3
        for g in range(0, K, SUB * SUB):
            xt = tl.load(x_rows + g, mask=mask3, other=0.0)
            t = tl.dot(xt, hb)
            t_hi = t.to(in_dt)
            t_lo = (t - t_hi.to(tl.float32)).to(in_dt)
            y = tl.dot(hb, t_lo, tl.dot(hb, t_hi))
            q = _libdevice.float2int_rn(y * inv[:, None, None]).to(tl.int8)
            tl.store(q_rows + g, q, mask=mask3)
        tl.store(s_ptr + rows, amax * (1.0 / 127.0), mask=row_mask)

    # token rows per program for the fused rotate+quantize kernel: the batch dim of the dots can be small, and
    # small tiles keep pass 2's re-read of x inside L2 and give the SMs ~1000 programs for a 4096-token call
    _ROT_QUANT_ROWS = 4

    @_no_compile
    def _rotate_quantize_act_int8_triton(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"fused rotate+quantize needs a bf16/fp16 input, got {x.dtype}")
        sub = _hadamard_sub(group)
        if sub is None or x.shape[1] % group != 0:
            raise ValueError(f"fused rotate+quantize needs K % group == 0 and group in {{256, 4096}}, "
                             f"got K={x.shape[1]} group={group}")
        if x.stride(1) != 1:
            x = x.contiguous()
        m, k = x.shape
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        if m == 0:
            return q, scale
        h = hadamard_on(sub, x.device, x.dtype)
        rows = _ROT_QUANT_ROWS
        with _on_device(x.device):
            _rot_quant_act_kernel[(_ceil_div(m, rows),)](x, h, q, scale, m, k, x.stride(0), q.stride(0),
                                                         ROWS=rows, SUB=sub, num_warps=4 if k <= 4096 else 8,
                                                         num_stages=1)
        return q, scale

    # ---- nvfp4: dequantize to the compute dtype, and quantize activations for the native FP4 matmul

    @triton.jit
    def _swizzled_offset(rows, cols, n_col_blocks):
        """Offset of scale (row, col) in the cuBLAS block-scale layout of to_blocked (128 x 4 tiles)."""
        return (((rows // 128) * n_col_blocks + cols // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4
                + cols % 4)

    @triton.jit
    def _nvfp4_dequant_kernel(q_ptr, s_ptr, g_ptr, lut_ptr, out_ptr, R, C, NB, n_col_blocks, stride_q, stride_o,
                              BLOCK_R: tl.constexpr, BLOCK_B: tl.constexpr):
        """out[r, c] = e2m1(code) * block_scale * per-tensor scale; BLOCK_B packed bytes = 2 * BLOCK_B values."""
        rows = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        byts = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
        mask = (rows[:, None] < R) & (byts[None, :] < NB)
        b = tl.load(q_ptr + rows[:, None] * stride_q + byts[None, :], mask=mask, other=0).to(tl.int32)
        hi = tl.load(lut_ptr + ((b >> 4) & 15))  # the first value of a pair sits in the high nibble
        lo = tl.load(lut_ptr + (b & 15))
        s_off = _swizzled_offset(rows[:, None], (byts // 8)[None, :], n_col_blocks)  # 8 bytes = one 16-block
        s = tl.load(s_ptr + s_off, mask=mask, other=0.0).to(tl.float32) * tl.load(g_ptr)
        vals = tl.interleave(hi * s, lo * s)  # [BLOCK_R, 2 * BLOCK_B]
        cols = tl.program_id(1) * (2 * BLOCK_B) + tl.arange(0, 2 * BLOCK_B)
        omask = (rows[:, None] < R) & (cols[None, :] < C)
        tl.store(out_ptr + rows[:, None] * stride_o + cols[None, :], vals.to(out_ptr.dtype.element_ty), mask=omask)

    @_no_compile
    def _dequantize_nvfp4_triton(packed, block_scales, per_tensor_scale, orig_shape, dtype) -> torch.Tensor:
        rows, cols = orig_shape
        nb = packed.shape[1]
        out = torch.empty((rows, cols), dtype=dtype, device=packed.device)
        lut = _E2M1_LUT_ON.get(packed.device)
        if lut is None:
            lut = _E2M1_LUT_ON[packed.device] = _E2M1_LUT.to(packed.device, torch.float32)
        g = per_tensor_scale.reshape(1).to(device=packed.device, dtype=torch.float32)
        br, bb = 32, 64
        with _on_device(packed.device):
            _nvfp4_dequant_kernel[(_ceil_div(rows, br), _ceil_div(nb, bb))](
                packed, block_scales, g, lut, out, rows, cols, nb, _ceil_div(nb * 2 // 16, 4), packed.stride(0),
                out.stride(0), BLOCK_R=br, BLOCK_B=bb, num_warps=4)
        return out

    @triton.jit
    def _e2m1_value(code):
        """Magnitude of an e2m1 code 0..7: 0, 0.5, 1, 1.5, 2, 3, 4, 6."""
        return tl.where(code < 4, code * 0.5,
                        tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0))))

    @triton.jit
    def _round_e4m3(s):
        """fp32 s in [0, 448] rounded to the nearest e4m3 value (ties to even), still fp32, so the cast to float8e4nv
        after it is exact. Triton's own cast is not portable: 3.6 on sm_89 truncates to fp16 first (cvt.rz.f16.f32),
        a double rounding that lands on the other e4m3 neighbour just above a midpoint (200.03 -> 192, not 208)."""
        e = tl.maximum(((s.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127, -6)  # binade; subnormals below 2^-6
        step = ((e + 124) << 23).to(tl.float32, bitcast=True)  # 2^(e-3): 3 mantissa bits
        inv = ((130 - e) << 23).to(tl.float32, bitcast=True)  # 2^(3-e), so both products are exact
        return _libdevice.rint(s * inv) * step

    @triton.jit(do_not_specialize=["seed"])  # a new seed every call must not mean a new compiled kernel
    def _nvfp4_quant_act_kernel(x_ptr, q_ptr, s_ptr, g_ptr, M, K, n_col_blocks, stride_x, stride_q, seed,
                                BLOCK_M: tl.constexpr, GROUPS: tl.constexpr, STOCHASTIC: tl.constexpr):
        """NVFP4 of activations, as quantize_nvfp4 rounds: per 16-value block amax / 6 / g -> e4m3 scale, values /
        (g * scale) -> nearest e2m1 (ties to even), packed two per byte (first in the high nibble).
        STOCHASTIC: the value rounds to the lower or upper e2m1 neighbour with probability by distance (unbiased:
        the expectation is the value itself), for gradients."""
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = tl.program_id(1) * (GROUPS * 16) + tl.arange(0, GROUPS * 16)
        mask = (rows[:, None] < M) & (cols[None, :] < K)
        x = tl.load(x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr)
        x3 = tl.reshape(x, (BLOCK_M, GROUPS, 16))
        amax = tl.max(tl.abs(x3), axis=2)
        scaled = tl.minimum(_libdevice.div_rn(_libdevice.div_rn(amax, 6.0), g), 448.0)
        s8 = _round_e4m3(scaled).to(tl.float8e4nv)
        if STOCHASTIC:  # scale rounded up, never down: no value clips at 6 or flushes to 0, both biased to zero
            sf = s8.to(tl.float32)
            # the next e4m3 value: 3 mantissa bits per binade, 2^-9 apart among the subnormals (log2(0) = -inf)
            step = tl.maximum(_libdevice.exp2(tl.floor(_libdevice.log2(sf)) - 3.0), 0.001953125)
            s8 = tl.where(sf < scaled, sf + step, sf).to(tl.float8e4nv)
        total = g * s8.to(tl.float32)
        safe = tl.where(total == 0.0, 1.0, total)
        v = _libdevice.div_rn(x3, safe[:, :, None])
        v = tl.minimum(tl.maximum(v, -6.0), 6.0)
        v = tl.where((total == 0.0)[:, :, None], 0.0, v)
        a = tl.abs(v)
        if STOCHASTIC:
            lo_code = ((a >= 0.5).to(tl.int32) + (a >= 1.0).to(tl.int32) + (a >= 1.5).to(tl.int32)
                       + (a >= 2.0).to(tl.int32) + (a >= 3.0).to(tl.int32) + (a >= 4.0).to(tl.int32)
                       + (a >= 6.0).to(tl.int32))
            hi_code = tl.minimum(lo_code + 1, 7)
            lo = _e2m1_value(lo_code)
            span = _e2m1_value(hi_code) - lo
            p = tl.where(span > 0.0, (a - lo) / tl.where(span > 0.0, span, 1.0), 0.0)
            offs = rows[:, None] * K + cols[None, :]
            r = tl.reshape(tl.rand(seed, offs.to(tl.int32)), (BLOCK_M, GROUPS, 16))
            code = tl.where(r < p, hi_code, lo_code)
        else:
            code = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
                    + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)
                    + (a > 5.0).to(tl.int32))
            tie = (a == 0.25) | (a == 0.75) | (a == 1.25) | (a == 1.75) | (a == 2.5) | (a == 3.5) | (a == 5.0)
            code = tl.where(tie & ((code % 2) == 1), code + 1, code)
        code = tl.minimum(code, 7) | tl.where(v < 0.0, 8, 0)
        hi, lo = tl.split(tl.reshape(code, (BLOCK_M, GROUPS * 8, 2)))
        packed = ((hi << 4) | lo).to(tl.uint8)
        byts = tl.program_id(1) * (GROUPS * 8) + tl.arange(0, GROUPS * 8)
        tl.store(q_ptr + rows[:, None] * stride_q + byts[None, :], packed,
                 mask=(rows[:, None] < M) & (byts[None, :] < K // 2))
        gcols = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
        tl.store(s_ptr + _swizzled_offset(rows[:, None], gcols[None, :], n_col_blocks), s8,
                 mask=(rows[:, None] < M) & (gcols[None, :] < K // 16))

    @_no_compile
    def _quantize_act_nvfp4_triton(x: torch.Tensor, stochastic: bool = False, seed: int = 0):
        if x.stride(1) != 1:
            x = x.contiguous()
        m, k = x.shape
        g = (x.abs().amax().float().clamp(min=1e-12) / (F8_E4M3_MAX * F4_E2M1_MAX)).reshape(1)
        q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        n_col_blocks = _ceil_div(k // 16, 4)
        scales = torch.zeros((_roundup(max(m, 1), 128), n_col_blocks * 4), dtype=torch.float8_e4m3fn,
                             device=x.device)
        if m == 0:
            return q, scales, g
        bm, groups = 16, 8
        with _on_device(x.device):
            _nvfp4_quant_act_kernel[(_ceil_div(m, bm), _ceil_div(k // 16, groups))](
                x, q, scales, g, m, k, n_col_blocks, x.stride(0), q.stride(0), seed, BLOCK_M=bm, GROUPS=groups,
                STOCHASTIC=stochastic, num_warps=4)
        return q, scales, g

    @triton.jit
    def _nvfp4_wt_kernel(q_ptr, s_ptr, g_ptr, lut_ptr, gt_ptr, qo_ptr, so_ptr, amax_ptr, N, K, n_col_blocks_w,
                         n_col_blocks_t, stride_q, stride_qo, DT: tl.constexpr, AMAX: tl.constexpr,
                         BLOCK_K: tl.constexpr, GROUPS: tl.constexpr):
        """W^T of a stored NVFP4 weight W [N, K], requantized to NVFP4 with its 16-blocks along N, straight from W's
        packed codes and block scales: the result of _quantize_act_nvfp4_triton(dequantize(W, dtype).t()) bit for bit,
        with no dequantized or transposed copy in memory. A program decodes the W tile of rows n (GROUPS * 16) by
        columns k (BLOCK_K) exactly as _nvfp4_dequant_kernel does (e2m1 * (block scale * per-tensor scale) in fp32,
        rounded to the grad dtype DT: 0 bf16, 1 fp16, 2 fp32), transposes it in registers and rounds it as the
        activation kernel does to nearest (ties to even) with W^T's per-tensor scale gt.
        AMAX: only write the tile's largest |value| (amax_ptr[program]), from which W^T's per-tensor scale is made."""
        n = (tl.program_id(1) * (GROUPS * 16) + tl.arange(0, GROUPS * 16)).to(tl.int64)  # rows of W = columns of W^T
        byts = tl.program_id(0) * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)  # W's packed bytes (two k each)
        mask = (n[:, None] < N) & (byts[None, :] < K // 2)
        b = tl.load(q_ptr + n[:, None] * stride_q + byts[None, :], mask=mask, other=0).to(tl.int32)
        hi = tl.load(lut_ptr + ((b >> 4) & 15))  # the first value of a pair sits in the high nibble
        lo = tl.load(lut_ptr + (b & 15))
        s_off = _swizzled_offset(n[:, None], (byts // 8)[None, :], n_col_blocks_w)  # 8 bytes = one 16-block
        s = tl.load(s_ptr + s_off, mask=mask, other=0.0).to(tl.float32) * tl.load(g_ptr)
        w = tl.interleave(hi * s, lo * s)  # [GROUPS * 16, BLOCK_K] = W[n, k], fp32 as the dequantize kernel has it
        if DT == 0:  # ... and as it stores it: rounded to the grad dtype, which is what W^T was quantized from
            w = w.to(tl.bfloat16).to(tl.float32)
        elif DT == 1:
            w = w.to(tl.float16).to(tl.float32)
        if AMAX:
            tl.store(amax_ptr + tl.program_id(0) * tl.num_programs(1) + tl.program_id(1),
                     tl.max(tl.max(tl.abs(w), axis=1), axis=0))
        else:
            rows = (tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)  # rows of W^T = k
            g = tl.load(gt_ptr)
            x3 = tl.reshape(tl.trans(w), (BLOCK_K, GROUPS, 16))
            # from here on as _nvfp4_quant_act_kernel (STOCHASTIC=False), line for line
            amax = tl.max(tl.abs(x3), axis=2)
            scaled = tl.minimum(_libdevice.div_rn(_libdevice.div_rn(amax, 6.0), g), 448.0)
            s8 = _round_e4m3(scaled).to(tl.float8e4nv)
            total = g * s8.to(tl.float32)
            safe = tl.where(total == 0.0, 1.0, total)
            v = _libdevice.div_rn(x3, safe[:, :, None])
            v = tl.minimum(tl.maximum(v, -6.0), 6.0)
            v = tl.where((total == 0.0)[:, :, None], 0.0, v)
            a = tl.abs(v)
            code = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
                    + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)
                    + (a > 5.0).to(tl.int32))
            tie = (a == 0.25) | (a == 0.75) | (a == 1.25) | (a == 1.75) | (a == 2.5) | (a == 3.5) | (a == 5.0)
            code = tl.where(tie & ((code % 2) == 1), code + 1, code)
            code = tl.minimum(code, 7) | tl.where(v < 0.0, 8, 0)
            c_hi, c_lo = tl.split(tl.reshape(code, (BLOCK_K, GROUPS * 8, 2)))
            packed = ((c_hi << 4) | c_lo).to(tl.uint8)
            obyts = tl.program_id(1) * (GROUPS * 8) + tl.arange(0, GROUPS * 8)
            tl.store(qo_ptr + rows[:, None] * stride_qo + obyts[None, :], packed,
                     mask=(rows[:, None] < K) & (obyts[None, :] < N // 2))
            gcols = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
            tl.store(so_ptr + _swizzled_offset(rows[:, None], gcols[None, :], n_col_blocks_t), s8,
                     mask=(rows[:, None] < K) & (gcols[None, :] < N // 16))

    _WT_DTYPES = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}

    @_no_compile
    def _nvfp4_weight_t_triton(qw: "QuantWeight", dtype, g: torch.Tensor | None = None, block_k: int = 32,
                               groups: int = 4, num_warps: int = 4):
        # block_k 32 / groups 4: the fastest tile on an RTX 5090 for every Krea 2 weight (scripts/bench_i8_grad.py,
        # 2026-12-02: 6144 x 6144 0.307 -> 0.148 ms), half the time of 64 / 8
        """W^T requantized (see _nvfp4_wt_kernel): (packed uint8 [K, N/2], swizzled e4m3 scales, fp32 per-tensor scale
        [1]) as _quantize_act_nvfp4_triton(qw.dequantize(dtype).t().contiguous()) returns them. `g`: W^T's per-tensor
        scale when already known (it depends on the weight and dtype only); else one extra pass over the codes."""
        n, k = qw.orig_shape
        packed, bs = qw.qdata, qw.scale
        if not _wt_kernel_takes(qw, dtype):
            raise ValueError(f"fused W^T requantization does not take this weight ({qw.orig_shape}, stored "
                             f"{tuple(packed.shape)}, {dtype})")
        dev = packed.device
        lut = _E2M1_LUT_ON.get(dev)
        if lut is None:
            lut = _E2M1_LUT_ON[dev] = _E2M1_LUT.to(dev, torch.float32)
        gw = qw.scale2.reshape(1).to(device=dev, dtype=torch.float32)
        ncb_w = _ceil_div(packed.shape[1] * 2 // 16, 4)
        ncb_t = _ceil_div(n // 16, 4)
        q = torch.empty((k, n // 2), dtype=torch.uint8, device=dev)
        scales = torch.zeros((_roundup(max(k, 1), 128), ncb_t * 4), dtype=torch.float8_e4m3fn, device=dev)
        grid = (_ceil_div(k, block_k), _ceil_div(n, groups * 16))
        with _on_device(dev):
            if g is None:
                part = torch.empty(grid[0] * grid[1], dtype=torch.float32, device=dev)
                _nvfp4_wt_kernel[grid](packed, bs, gw, lut, gw, q, scales, part, n, k, ncb_w, ncb_t, packed.stride(0),
                                       q.stride(0), DT=_WT_DTYPES[dtype], AMAX=True, BLOCK_K=block_k, GROUPS=groups,
                                       num_warps=num_warps)
                # the expression _quantize_act_nvfp4_triton uses on the dequantized tensor (amax of the same values)
                g = (part.amax().clamp(min=1e-12) / (F8_E4M3_MAX * F4_E2M1_MAX)).reshape(1)
            _nvfp4_wt_kernel[grid](packed, bs, gw, lut, g, q, scales, g, n, k, ncb_w, ncb_t, packed.stride(0),
                                   q.stride(0), DT=_WT_DTYPES[dtype], AMAX=False, BLOCK_K=block_k, GROUPS=groups,
                                   num_warps=num_warps)
        return q, scales, g

    # ---- nvfp4_fused_lora: the activations' NVFP4 and the low-rank down projection in one pass; the FP4 GEMM with
    # the low-rank up projection and the bias in its epilogue

    @triton.jit
    def _nvfp4_block_codes(x, g, rows, cols, K, seed, BLOCK_M: tl.constexpr, GROUPS: tl.constexpr,
                           STOCHASTIC: tl.constexpr):
        """The NVFP4 of an fp32 tile x [BLOCK_M, GROUPS * 16] (absolute rows / cols, row length K) with per-tensor
        scale g, line for line as _nvfp4_quant_act_kernel rounds it: (packed codes [BLOCK_M, GROUPS * 8] uint8, first
        value in the high nibble; e4m3 block scales [BLOCK_M, GROUPS])."""
        x3 = tl.reshape(x, (BLOCK_M, GROUPS, 16))
        amax = tl.max(tl.abs(x3), axis=2)
        scaled = tl.minimum(_libdevice.div_rn(_libdevice.div_rn(amax, 6.0), g), 448.0)
        s8 = _round_e4m3(scaled).to(tl.float8e4nv)
        if STOCHASTIC:
            sf = s8.to(tl.float32)
            step = tl.maximum(_libdevice.exp2(tl.floor(_libdevice.log2(sf)) - 3.0), 0.001953125)
            s8 = tl.where(sf < scaled, sf + step, sf).to(tl.float8e4nv)
        total = g * s8.to(tl.float32)
        safe = tl.where(total == 0.0, 1.0, total)
        v = _libdevice.div_rn(x3, safe[:, :, None])
        v = tl.minimum(tl.maximum(v, -6.0), 6.0)
        v = tl.where((total == 0.0)[:, :, None], 0.0, v)
        a = tl.abs(v)
        if STOCHASTIC:
            lo_code = ((a >= 0.5).to(tl.int32) + (a >= 1.0).to(tl.int32) + (a >= 1.5).to(tl.int32)
                       + (a >= 2.0).to(tl.int32) + (a >= 3.0).to(tl.int32) + (a >= 4.0).to(tl.int32)
                       + (a >= 6.0).to(tl.int32))
            hi_code = tl.minimum(lo_code + 1, 7)
            lo = _e2m1_value(lo_code)
            span = _e2m1_value(hi_code) - lo
            p = tl.where(span > 0.0, (a - lo) / tl.where(span > 0.0, span, 1.0), 0.0)
            offs = rows[:, None] * K + cols[None, :]
            r = tl.reshape(tl.rand(seed, offs.to(tl.int32)), (BLOCK_M, GROUPS, 16))
            code = tl.where(r < p, hi_code, lo_code)
        else:
            code = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
                    + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)
                    + (a > 5.0).to(tl.int32))
            tie = (a == 0.25) | (a == 0.75) | (a == 1.25) | (a == 1.75) | (a == 2.5) | (a == 3.5) | (a == 5.0)
            code = tl.where(tie & ((code % 2) == 1), code + 1, code)
        code = tl.minimum(code, 7) | tl.where(v < 0.0, 8, 0)
        hi, lo = tl.split(tl.reshape(code, (BLOCK_M, GROUPS * 8, 2)))
        return ((hi << 4) | lo).to(tl.uint8), s8

    @triton.jit(do_not_specialize=["seed"])
    def _nvfp4_quant_proj_kernel(x_ptr, p_ptr, q_ptr, s_ptr, g_ptr, h_ptr, M, K, R, n_col_blocks, stride_x, stride_q,
                                 spk, spr, stride_h, seed, BLOCK_M: tl.constexpr, GROUPS: tl.constexpr,
                                 BLOCK_R: tl.constexpr, STOCHASTIC: tl.constexpr):
        """_nvfp4_quant_act_kernel's NVFP4 of x [M, K] and h = x @ p [M, R] in the same pass (p read through (spk, spr)
        as [K, R]: a low-rank down projection, x's dtype on the tensor cores, fp32 accumulate, one rounding to h's
        dtype). One program per BLOCK_M rows walks all of K, so every x tile is read once for both."""
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        rr = tl.arange(0, BLOCK_R)
        g = tl.load(g_ptr)
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for k0 in range(0, K, GROUPS * 16):
            cols = k0 + tl.arange(0, GROUPS * 16)
            mask = (rows[:, None] < M) & (cols[None, :] < K)
            xr = tl.load(x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0)
            p = tl.load(p_ptr + cols[:, None] * spk + rr[None, :] * spr, mask=(cols[:, None] < K) & (rr[None, :] < R),
                        other=0.0)
            acc = tl.dot(xr, p, acc)
            packed, s8 = _nvfp4_block_codes(xr.to(tl.float32), g, rows, cols, K, seed, BLOCK_M, GROUPS, STOCHASTIC)
            byts = k0 // 2 + tl.arange(0, GROUPS * 8)
            tl.store(q_ptr + rows[:, None] * stride_q + byts[None, :], packed,
                     mask=(rows[:, None] < M) & (byts[None, :] < K // 2))
            gcols = k0 // 16 + tl.arange(0, GROUPS)
            tl.store(s_ptr + _swizzled_offset(rows[:, None], gcols[None, :], n_col_blocks), s8,
                     mask=(rows[:, None] < M) & (gcols[None, :] < K // 16))
        tl.store(h_ptr + rows[:, None] * stride_h + rr[None, :], acc.to(h_ptr.dtype.element_ty),
                 mask=(rows[:, None] < M) & (rr[None, :] < R))

    @_no_compile
    def _quantize_act_nvfp4_proj_triton(x: torch.Tensor, p_rk: torch.Tensor, stochastic: bool = False, seed: int = 0):
        """(_quantize_act_nvfp4_triton(x, stochastic, seed), x @ p_rk^T) from one kernel; p_rk [R, K] (any strides) in
        x's dtype; the projection [M, R] in x's dtype."""
        if x.stride(1) != 1:
            x = x.contiguous()
        m, k = x.shape
        r = p_rk.shape[0]
        if p_rk.shape[1] != k or p_rk.dtype != x.dtype or k % 16:
            raise ValueError(f"projection {tuple(p_rk.shape)} {p_rk.dtype} for activations {tuple(x.shape)} {x.dtype}")
        block_r = max(16, triton.next_power_of_2(r))
        if block_r > _PROJ_MAX_R:
            raise ValueError(f"rank {r} is above the fused projection's {_PROJ_MAX_R}")
        g = (x.abs().amax().float().clamp(min=1e-12) / (F8_E4M3_MAX * F4_E2M1_MAX)).reshape(1)
        q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        n_col_blocks = _ceil_div(k // 16, 4)
        scales = torch.zeros((_roundup(max(m, 1), 128), n_col_blocks * 4), dtype=torch.float8_e4m3fn,
                             device=x.device)
        h = torch.empty((m, r), dtype=x.dtype, device=x.device)
        if m == 0:
            return q, scales, g, h
        bm, groups = 16, 8
        with _on_device(x.device):
            _nvfp4_quant_proj_kernel[(_ceil_div(m, bm),)](
                x, p_rk, q, scales, g, h, m, k, r, n_col_blocks, x.stride(0), q.stride(0), p_rk.stride(1),
                p_rk.stride(0), h.stride(0), seed, BLOCK_M=bm, GROUPS=groups, BLOCK_R=block_r, STOCHASTIC=stochastic,
                num_warps=4)
        return q, scales, g, h

    @triton.jit
    def _nvfp4_gemm_kernel(a_ptr, as_ptr, ag_ptr, b_ptr, bs_ptr, bg_ptr, bias_ptr, h_ptr, l_ptr, out_ptr,
                           M, N, K, R, a_ncb, b_ncb, sam, sbn, sh, slr, sln, som,
                           HAS_BIAS: tl.constexpr, HAS_LR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                           BK: tl.constexpr, BLOCK_R: tl.constexpr, R_TILES: tl.constexpr, GROUP_M: tl.constexpr):
        """out [M, N] = (a x b^T) * ag * bg (+ bias[n]) (+ h @ l^T): a [M, K/2] and b [N, K/2] packed e2m1 (both with
        the same nibble order: the dot sums over K, and a pair of values shares its 16-block, so which nibble comes
        first does not change it) with swizzled e4m3 16-block scales (NVFP4) multiplied by tl.dot_scaled in fp32;
        h [M, R] and l read through (slr, sln) as [R, N] are a low-rank term (_lora_acc) added before the one
        rounding to out's dtype."""
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BM)
        num_n = tl.cdiv(N, BN)
        per_group = GROUP_M * num_n
        first_m = (pid // per_group) * GROUP_M
        size_m = tl.minimum(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % per_group) % size_m
        pid_n = (pid % per_group) // size_m
        rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        kb = tl.arange(0, BK // 2)
        kg = tl.arange(0, BK // 16)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            byts = k0 // 2 + kb
            grp = k0 // 16 + kg
            a = tl.load(a_ptr + rm[:, None] * sam + byts[None, :], mask=(rm[:, None] < M) & (byts[None, :] < K // 2),
                        other=0)
            b = tl.load(b_ptr + rn[:, None] * sbn + byts[None, :], mask=(rn[:, None] < N) & (byts[None, :] < K // 2),
                        other=0)
            sa = tl.load(as_ptr + _swizzled_offset(rm[:, None], grp[None, :], a_ncb),
                         mask=(rm[:, None] < M) & (grp[None, :] < K // 16), other=0.0)
            sb = tl.load(bs_ptr + _swizzled_offset(rn[:, None], grp[None, :], b_ncb),
                         mask=(rn[:, None] < N) & (grp[None, :] < K // 16), other=0.0)
            acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
        v = acc * (tl.load(ag_ptr) * tl.load(bg_ptr))
        if HAS_BIAS:
            v = v + tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        if HAS_LR:
            v = v + _lora_acc(tl.zeros((BM, BN), dtype=tl.float32), h_ptr, l_ptr, rm, rn, M, N, R, sh, slr, sln,
                              BLOCK_R, R_TILES)
        tl.store(out_ptr + rm[:, None] * som + rn[None, :], v.to(out_ptr.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @_no_compile
    def _nvfp4_gemm_triton(a, a_scales, a_g, b, b_scales, b_g, n: int, dtype, bias=None, lr=None) -> torch.Tensor:
        """nvfp4_gemm on the triton kernel: lr = (h [M, R], l [n, R]) in `dtype` or None."""
        m, kh = a.shape
        k = kh * 2
        if b.shape[1] != kh or b.shape[0] < n or a.stride(1) != 1 or b.stride(1) != 1 or k % 32:
            raise ValueError(f"nvfp4 GEMM operands {tuple(a.shape)} x {tuple(b.shape)} for {n} outputs")
        if not (a_scales.is_contiguous() and b_scales.is_contiguous()):
            raise ValueError("the block scales must be contiguous (swizzled layout)")
        out = torch.empty((m, n), dtype=dtype, device=a.device)
        if m == 0 or n == 0:
            return out
        if lr is not None:
            h, lw = lr
            if h.shape[0] != m or lw.shape[0] != n or h.shape[1] != lw.shape[1] or h.stride(1) != 1:
                raise ValueError(f"low-rank term {tuple(h.shape)} x {tuple(lw.shape)} for a [{m}, {n}] GEMM")
            r = h.shape[1]
            block_r, r_tiles = _lora_tiles(r)
        else:
            h = lw = out
            r, block_r, r_tiles = 0, 16, 1
        bm, bn, bk = _NVFP4_GEMM_TILE
        ag = a_g.reshape(1).to(device=a.device, dtype=torch.float32)
        bg = b_g.reshape(1).to(device=a.device, dtype=torch.float32)
        grid = (_ceil_div(m, bm) * _ceil_div(n, bn),)
        with _on_device(a.device):
            _nvfp4_gemm_kernel[grid](
                a, a_scales, ag, b, b_scales, bg, bias if bias is not None else out, h, lw, out, m, n, k, r,
                _ceil_div(k // 16, 4), _ceil_div(k // 16, 4), a.stride(0), b.stride(0), h.stride(0),
                lw.stride(1), lw.stride(0), out.stride(0), HAS_BIAS=bias is not None, HAS_LR=lr is not None,
                BM=bm, BN=bn, BK=bk, BLOCK_R=block_r, R_TILES=r_tiles, GROUP_M=8, num_warps=_NVFP4_GEMM_WARPS,
                num_stages=_NVFP4_GEMM_STAGES)
        return out

_E2M1_LUT_ON: dict = {}  # the e2m1 value table per CUDA device, for the dequantize kernel
# The fused W^T requantization of the fp4 backward has its own switch: a failure there falls back to the unfused path
# (dequantize, transpose, quantize) and leaves the other kernels on.
USE_TRITON_NVFP4_WT = HAS_TRITON and os.environ.get("RULZ_NVFP4_WT_TRITON", "1") != "0"
# nvfp4_fused_lora's two kernels have their own switches: the activations' NVFP4 with the low-rank down projection in
# the same pass, and the FP4 GEMM with the up projection and the bias in its epilogue
USE_TRITON_NVFP4_PROJ = HAS_TRITON and os.environ.get("RULZ_NVFP4_PROJ_TRITON", "1") != "0"
USE_TRITON_NVFP4_GEMM = HAS_TRITON and os.environ.get("RULZ_NVFP4_GEMM_TRITON", "1") != "0"
_PROJ_MAX_R = 256  # the fused projection keeps an [16, rank] fp32 accumulator per program: above this, two passes
_NVFP4_GEMM_TILE = (128, 128, 128)  # (BM, BN, BK) of the triton FP4 GEMM (BK: 128 values = 8 scale blocks)
_NVFP4_GEMM_WARPS = 8
_NVFP4_GEMM_STAGES = 3
_NVFP4_GEMM_CHECKED: set = set()  # directions ("forward", "backward") whose first triton GEMM matched torch._scaled_mm
NVFP4_GEMM_CHECK_TOL = 2.0 ** -6  # |triton - torch._scaled_mm| / max|torch._scaled_mm| allowed at that check


def _disable_triton(stage: str, exc: Exception) -> None:
    global USE_TRITON
    if USE_TRITON:
        USE_TRITON = False
        log.warning("triton %s kernel failed (%s: %s); W8A8 falls back to eager elementwise kernels",
                    stage, type(exc).__name__, exc)


def _disable_int8_grad_triton(exc: Exception) -> None:
    global USE_TRITON_INT8_GRAD
    if USE_TRITON_INT8_GRAD:
        USE_TRITON_INT8_GRAD = False
        log.warning("triton int8 backward kernel failed (%s: %s); int8 backward uses torch._int_mm + rescale",
                    type(exc).__name__, exc)


def _disable_int8_grad_kmajor(exc: Exception) -> None:
    global USE_INT8_GRAD_KMAJOR
    if USE_INT8_GRAD_KMAJOR:
        USE_INT8_GRAD_KMAJOR = False
        log.warning("int8 backward with a k-major weight copy failed (%s: %s); the fused kernel reads the weight as "
                    "stored for the rest of the run", type(exc).__name__, exc)


_CAPABILITY: dict = {}


def _cuda_capability(device) -> tuple[int, int] | None:
    """(major, minor) of a CUDA device, cached; None for anything else (CPU, ROCm)."""
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip is not None:
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _CAPABILITY:
        _CAPABILITY[index] = tuple(torch.cuda.get_device_capability(index))
    return _CAPABILITY[index]


def int8_grad_k_major(m: int, device) -> bool:
    """Whether the fused int8 backward GEMM of M token rows reads a k-major copy of the weight (RULZ_INT8_GRAD_KMAJOR).
    auto: on compute capability 8.x (RTX 30 / 40, A100), whose int8 MMA reorders the stored weight's bytes in the main
    loop, from INT8_GRAD_KMAJOR_MIN_M rows on; Hopper and Blackwell read the weight as stored (not measured either way:
    scripts/bench_i8_grad.py compares both). 1 always, 0 never."""
    if not USE_INT8_GRAD_KMAJOR or INT8_GRAD_KMAJOR in ("0", "off", "false", "no"):
        return False
    if INT8_GRAD_KMAJOR in ("1", "on", "true", "yes"):
        return True
    if m < INT8_GRAD_KMAJOR_MIN_M:
        return False
    cap = _cuda_capability(device)
    return cap is not None and cap[0] == 8


# ---- triton's prefetch pass and the int8 backward kernel (RTX 30 / RTX 40)
#
# Since triton 3.8 the prefetch pass, which triton runs on sm_8x only (Ampere and Ada: RTX 30, RTX 40, A100), carries
# the 8-bit operands of a GEMM loop's next iteration one byte per register, so an int8 GEMM can spill registers
# (OneTrainer found it slow on its own 8-bit matmul and compiles that without the pass; scripts/check_triton_prefetch.py
# shows the spills for this kernel). install_prefetch_skip leaves the pass out of the int8 backward kernel only: the
# instruction schedule changes, the results are bit for bit the same. Other kernels, and other GPUs, compile as
# before. RULZ_TRITON_PREFETCH=1 keeps the pass and touches nothing of triton's, for comparing.
KEEP_TRITON_PREFETCH = os.environ.get("RULZ_TRITON_PREFETCH", "0") == "1"
PREFETCH_SKIP_MIN_TRITON = (3, 8)  # older triton keeps the pass (see scripts/check_triton_prefetch.py)
PREFETCH_SKIP_KERNELS = ("_i8_grad_mm_kernel",)
PREFETCH_SKIP_STATE = "not tried"  # what install_prefetch_skip did: "installed", or why not
# The int8 backward kernel's NO_PREFETCH constexpr, True while the pass is left out of it. triton keys a compiled kernel
# on its constexprs, not on how its passes were patched, so this keeps a kernel compiled with the pass (in triton's
# cache on disk from an earlier version, or from a RULZ_TRITON_PREFETCH=1 run) from being reused without it, and the
# other way round.
INT8_GRAD_NO_PREFETCH = False
_PREFETCH_LOGGED: set = set()


def _triton_version(version: str) -> tuple[int, int]:
    """(major, minor) of a triton version string: "3.9.0" and triton-windows' "3.9.0.post30" -> (3, 9)."""
    parts = [int("".join(itertools.takewhile(str.isdigit, p)) or 0) for p in str(version).split(".")[:2]]
    return tuple(parts + [0] * (2 - len(parts)))


def _prefetch_patch():
    """(the patched make_ttgir's set of kernel names, triton's passes module, CUDABackend), the set None while triton
    is not patched. Raises when this triton has no such internals (triton-windows or a later triton may differ)."""
    from triton._C.libtriton import passes
    from triton.backends.nvidia.compiler import CUDABackend

    passes.ttgpuir.add_prefetch  # noqa: B018  (the pass this is about must exist)
    current = CUDABackend.__dict__["make_ttgir"]
    return getattr(getattr(current, "__func__", current), "_rulz_skip_prefetch", None), passes, CUDABackend


def _patch_prefetch(passes, CUDABackend) -> set:
    """Wrap triton's make_ttgir (records which kernel it compiles, per thread) and add_prefetch (adds the pass unless
    that kernel's name is in the returned set). Installed once per process: a reload of this module finds the set."""
    add_prefetch = passes.ttgpuir.add_prefetch
    current = CUDABackend.__dict__["make_ttgir"]
    if not isinstance(current, staticmethod):
        raise TypeError("CUDABackend.make_ttgir is not a staticmethod in this triton")
    make_ttgir = current.__func__
    names: set = set()
    local = threading.local()

    def add_prefetch_unless_skipped(*args, **kwargs):
        name = getattr(local, "kernel", None)
        if name is None or name not in names:
            return add_prefetch(*args, **kwargs)
        if name not in _PREFETCH_LOGGED:  # only sm_8x gets here: triton adds the pass for no other GPU
            _PREFETCH_LOGGED.add(name)
            log.info("Compiling %s without triton's prefetch pass (RTX 30 / 40 int8 GEMM; RULZ_TRITON_PREFETCH=1 "
                     "keeps it)", name)
        return None

    def make_ttgir_skipping_prefetch(mod, *args, **kwargs):
        try:
            name = mod.get_entry_func_name()
        except Exception:  # noqa: BLE001  (no name: the pass stays)
            name = None
        before = getattr(local, "kernel", None)
        local.kernel = name
        try:
            return make_ttgir(mod, *args, **kwargs)
        finally:
            local.kernel = before

    make_ttgir_skipping_prefetch._rulz_skip_prefetch = names
    add_prefetch_unless_skipped._rulz_original = add_prefetch
    passes.ttgpuir.add_prefetch = add_prefetch_unless_skipped
    try:
        CUDABackend.make_ttgir = staticmethod(make_ttgir_skipping_prefetch)
    except Exception:
        passes.ttgpuir.add_prefetch = add_prefetch
        raise
    return names


def install_prefetch_skip(names=PREFETCH_SKIP_KERNELS, force: bool = False) -> str:
    """Leave triton's prefetch pass out of the kernels `names` from their next compile on (sm_8x only; triton runs the
    pass nowhere else). Without `force`, RULZ_TRITON_PREFETCH=1 and a triton older than 3.8 keep it. Never raises:
    returns (and keeps in PREFETCH_SKIP_STATE) "installed", or why triton was left as it is."""
    global PREFETCH_SKIP_STATE, INT8_GRAD_NO_PREFETCH
    state = "installed"
    try:
        if not HAS_TRITON:
            state = "kept: triton unavailable"
        else:
            patched, passes, backend = _prefetch_patch()
            version = getattr(triton, "__version__", "0")
            if not force and KEEP_TRITON_PREFETCH:
                state = "kept: RULZ_TRITON_PREFETCH=1"
            elif not force and _triton_version(version) < PREFETCH_SKIP_MIN_TRITON:
                state = f"kept: triton {version} is older than 3.8"
            if state != "installed":
                if patched is not None:  # an earlier import of this module patched triton: leave these kernels out
                    patched.difference_update(names)
            else:
                (patched if patched is not None else _patch_prefetch(passes, backend)).update(names)
    except Exception as e:  # noqa: BLE001  (triton laid out otherwise: compile as before)
        state = f"kept: triton's prefetch pass could not be patched ({type(e).__name__}: {e})"
    PREFETCH_SKIP_STATE = state
    if "_i8_grad_mm_kernel" in names:
        INT8_GRAD_NO_PREFETCH = state == "installed"
    log.debug("triton prefetch pass for %s: %s", ", ".join(names), state)
    return state


def remove_prefetch_skip(names=PREFETCH_SKIP_KERNELS) -> None:
    """Give the kernels `names` triton's prefetch pass back from their next compile on (an A/B in one process)."""
    global INT8_GRAD_NO_PREFETCH, PREFETCH_SKIP_STATE
    try:
        patched = _prefetch_patch()[0] if HAS_TRITON else None
    except Exception:  # noqa: BLE001
        patched = None
    if patched is not None:
        patched.difference_update(names)
    if "_i8_grad_mm_kernel" in names:
        INT8_GRAD_NO_PREFETCH = False
        PREFETCH_SKIP_STATE = "kept: remove_prefetch_skip"


install_prefetch_skip()


def _disable_lora_triton(stage: str, exc: Exception) -> None:
    global USE_TRITON_LORA
    if USE_TRITON_LORA:
        USE_TRITON_LORA = False
        log.warning("triton fused-LoRA %s kernel failed (%s: %s); fused_lora adds the LoRA with torch matmuls",
                    stage, type(exc).__name__, exc)


def quantize_act_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 of a [M, K] float tensor: returns (int8 [M, K], fp32 scale [M, 1]).

    Fused triton kernel on CUDA when available (one read of x, one write of the int8), else the eager
    two-pass version. Both round to nearest even; the scale is amax / 127 in fp32.
    """
    if USE_TRITON and x.is_cuda:
        try:
            return _quantize_act_int8_triton(x)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_triton("quantize_act_int8", e)
    return _quantize_act_int8_eager(x)


def _rescale(y_i32: torch.Tensor, row_scale: torch.Tensor, col_scale: torch.Tensor | None, dtype) -> torch.Tensor:
    """(y_i32 * row_scale[M,1] * col_scale[1,N]) -> dtype. Fused triton kernel on CUDA when available (one pass,
    single rounding to `dtype`), else the eager version (int32 read once, two roundings when col_scale is given)."""
    if USE_TRITON and y_i32.is_cuda:
        try:
            return _rescale_triton(y_i32, row_scale, col_scale, dtype)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_triton("rescale", e)
    return _rescale_eager(y_i32, row_scale, col_scale, dtype)


def rotate_quantize_act_int8(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_act_int8(rotate_act(x, group)) for int8_convrot layers: returns (int8 [M, K], fp32 scale [M, 1]).

    On CUDA with triton and a bf16/fp16 input the rotation is folded into the quantization kernel (one read of
    x, one int8 write; the rotated tensor is never materialized). That kernel keeps the rotated values in fp32
    where the separate path rounds them to the input dtype first, so int8 values can differ by 1 LSB from the
    two-step result (the fused one is the closer to the exact rotation). Other inputs take the two-step path.
    """
    fusable = x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[1] % group == 0
    if USE_TRITON and fusable and _hadamard_sub(group) is not None:
        try:
            return _rotate_quantize_act_int8_triton(x, group)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_triton("rotate_quantize_act_int8", e)
    return quantize_act_int8(rotate_act(x, group))


def _int_mm_padded(a_i8: torch.Tensor, b_i8: torch.Tensor) -> torch.Tensor:
    """torch._int_mm with the M<=16 restriction worked around by zero-padding rows.

    b_i8 must be a transposed view of a row-major tensor ([K, N] seen through .t()): that is the layout the
    cuBLAS int8 kernel is fast for; a row-major [K, N] mat2 is 3-4x slower.
    """
    m = a_i8.shape[0]
    if m <= 16:
        a_i8 = nn.functional.pad(a_i8, (0, 0, 0, 17 - m))
        return torch._int_mm(a_i8, b_i8)[:m]
    return torch._int_mm(a_i8, b_i8)


def w8a8_supported(x: torch.Tensor, qw: "QuantWeight") -> bool:
    if qw.fmt not in ("int8", "int8_convrot") or not x.is_cuda or not qw.qdata.is_cuda:
        return False
    n, k = qw.qdata.shape
    return k % 8 == 0 and n % 8 == 0 and x.shape[-1] == k


def _warn_w8a8_fallback(stage: str, exc: Exception) -> None:
    global _W8A8_WARNED
    if not _W8A8_WARNED:
        _W8A8_WARNED = True
        log.warning("int8 matmul %s failed (%s: %s); falling back to dequantized matmul for this call",
                    stage, type(exc).__name__, exc)


def _w8a8_int32(x2d: torch.Tensor, qw: "QuantWeight") -> tuple[torch.Tensor, torch.Tensor]:
    """x2d's per-token int8 activations (rotated first for int8_convrot) times the stored int8 weight: the int32
    product [M, N] and the activations' fp32 scale [M, 1]."""
    if qw.fmt == "int8_convrot":
        a_i8, a_scale = rotate_quantize_act_int8(x2d, qw.group)  # one fused kernel when triton is available
    else:
        a_i8, a_scale = quantize_act_int8(x2d)
    return _int_mm_padded(a_i8, qw.qdata.t()), a_scale


def w8a8_forward(x2d: torch.Tensor, qw: "QuantWeight", bias: torch.Tensor | None) -> torch.Tensor:
    """x2d [M, K] (any float dtype) -> [M, N] in x2d.dtype using torch._int_mm on the stored int8 weight."""
    y, a_scale = _w8a8_int32(x2d, qw)
    y = _rescale(y, a_scale, qw.scale.t(), x2d.dtype)
    if bias is not None:
        y.add_(bias.to(y.dtype))
    return y


def w8a8_backward_x(grad2d: torch.Tensor, qw: "QuantWeight", mode: str,
                    lora: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """grad wrt x for y = x W^T with W the (rotated) int8 weight; grad2d is [M, N]. Returns [M, K] in grad dtype.

    `lora` = (gh [M, R], down [R, K]) in grad2d's dtype (fused_lora) adds a LoRA's input gradient gh @ down: in the
    int8 kernel's epilogue, else as an addmm onto the GEMM's output (never a separate [M, K] tensor and add)."""
    gh = dn = None
    if lora is not None:
        gh, dn = lora
        if qw.fmt == "int8_convrot":
            # added before the inverse rotation at the end, as gh @ (down H): rotate_act is self-inverse (H
            # symmetric and orthonormal), so rotate(gx_rot + gh @ down H) == rotate(gx_rot) + gh @ down, and
            # rotating the [R, K] weight is free next to the extra [M, K] pass an add after the rotation would be
            dn = rotate_act(dn.float(), qw.group).to(grad2d.dtype)
    if mode == "int8":
        g = grad2d * qw.scale.t().to(grad2d.dtype)  # fold the per-output-row weight scale into grad_out
        g_i8, g_scale = quantize_act_int8(g)
        del g  # [M, N] in the grad dtype: not kept through the GEMM, at the block's backward peak
        gx = None
        if dn is not None and USE_TRITON_INT8_GRAD and USE_TRITON_LORA and _lora_kernel_device(grad2d):
            try:
                gx = _int8_grad_mm_triton(g_i8, g_scale, qw.qdata, grad2d.dtype, lora=(gh, dn))
                dn = None  # added in the epilogue
            except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                raise
            except Exception as e:  # noqa: BLE001
                _disable_lora_triton("int8 backward", e)
        if gx is None and USE_TRITON_INT8_GRAD and grad2d.is_cuda:  # one fused kernel: int8 GEMM + per-token rescale
            try:
                gx = _int8_grad_mm_triton(g_i8, g_scale, qw.qdata, grad2d.dtype)
            except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                raise
            except Exception as e:  # noqa: BLE001
                _disable_int8_grad_triton(e)
        if gx is None:
            w_nk = qw.qdata.t().contiguous().t()  # logical [N, K] in the layout the int8 kernel is fast for
            gx = _rescale(_int_mm_padded(g_i8, w_nk), g_scale, None, grad2d.dtype)  # [M, K], rotated basis
    else:  # exact: widen the stored (rotated) weight to the grad dtype; no inverse rotation of the weight
        w_rot = torch.empty(qw.qdata.shape, dtype=grad2d.dtype, device=grad2d.device)
        torch.mul(qw.qdata, qw.scale, out=w_rot)
        gx = grad2d @ w_rot
    if dn is not None:
        gx.addmm_(gh, dn)
    if qw.fmt == "int8_convrot":
        gx = rotate_act(gx, qw.group)  # inverse Hadamard: the forward rotated x, so grad_x = grad_xrot @ H
    return gx


# ---- fused_lora: a plain LoRA folded into a W8A8 layer's own kernels (after OneTrainer's LinearW8A8LoRAFunction)

_LORA_BLOCK_R_CAP = 64  # rank tile cap: bounds the epilogue's staged tiles (and shared memory) whatever the rank
_RESCALE_LORA_TILE = (64, 64)  # (BM, BN) of the forward's rescale + LoRA kernel


def _lora_tiles(r: int) -> tuple[int, int]:
    """(BLOCK_R, R_TILES) for rank r: a power of two from 16 (tl.dot's smallest K) to the cap, and the tile count."""
    block = min(max(16, 1 << max(r - 1, 0).bit_length()), _LORA_BLOCK_R_CAP)
    return block, _ceil_div(r, block)


def _lora_kernel_device(t: torch.Tensor) -> bool:
    return t.is_cuda or (_TRITON_INTERPRET and t.device.type == "cpu")


def _rescale_lora(y_i32: torch.Tensor, row_scale: torch.Tensor, col_scale: torch.Tensor, bias: torch.Tensor | None,
                  hd: torch.Tensor, up: torch.Tensor, scale: float, dtype) -> torch.Tensor:
    """_rescale(y_i32, row_scale, col_scale) (+ bias) + scale * hd @ up^T: one triton pass with a single rounding
    where it runs, else _rescale, the bias and one addmm (the LoRA product in fp32 onto the rescaled output)."""
    if USE_TRITON_LORA and _lora_kernel_device(y_i32):
        try:
            return _rescale_lora_triton(y_i32, row_scale, col_scale, bias, hd, up, scale, dtype)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_lora_triton("forward", e)
    y = _rescale(y_i32, row_scale, col_scale, dtype)
    if bias is not None:
        y.add_(bias.to(dtype))
    return y.addmm_(hd, up.t(), alpha=scale)


def w8a8_lora_forward(x2d: torch.Tensor, qw: "QuantWeight", bias: torch.Tensor | None, hd: torch.Tensor,
                      up: torch.Tensor, scale: float) -> torch.Tensor:
    """w8a8_forward(x2d, qw, bias) + scale * hd @ up^T, the LoRA's up projection added in the rescale pass;
    hd = the LoRA's down projection [M, R] and up [N, R], both in x2d's dtype. Returns [M, N] in x2d's dtype.
    (The LoRA reads x itself: an int8_convrot layer's rotation is its int8 path's alone.)"""
    y, a_scale = _w8a8_int32(x2d, qw)
    return _rescale_lora(y, a_scale, qw.scale.t(), bias, hd, up, scale, x2d.dtype)


def _save_qw(ctx, qw: "QuantWeight", *extra: torch.Tensor) -> None:
    """Keep a quantized weight for the backward through save_for_backward, not as a ctx attribute: gradient
    checkpointing then drops it with the rest of a checkpointed block's saved tensors and the recomputation saves it
    again (block swap relies on it: a ctx attribute would hold every streamed block's GPU copy until the backward).
    `extra` tensors are saved after it the same way (the last len(extra) of ctx.saved_tensors)."""
    ctx.qw_meta = (qw.fmt, tuple(qw.orig_shape), qw.group, qw.scale2 is not None, qw.lr_up is not None)
    ctx.save_for_backward(qw.qdata, qw.scale, *([qw.scale2] if qw.scale2 is not None else []),
                          *([qw.lr_up, qw.lr_down] if qw.lr_up is not None else []), *extra)


def _load_qw(ctx, saved: tuple | None = None) -> "QuantWeight":
    """The weight _save_qw kept (with its stabilizer's factors). Pass `saved` (ctx.saved_tensors) when the backward
    needs the extras too: a checkpointed block's saved tensors can be unpacked only once."""
    fmt, shape, group, has2, has_lr = ctx.qw_meta
    saved = ctx.saved_tensors if saved is None else saved
    i = 3 if has2 else 2
    lr = (saved[i], saved[i + 1]) if has_lr else (None, None)
    return QuantWeight(fmt, saved[0], saved[1], saved[2] if has2 else None, shape, group, *lr)


def _low_rank_out(x2d: torch.Tensor, qw: "QuantWeight") -> torch.Tensor:
    """The stabilizer's part of x2d @ W^T: (x2d @ L_down^T) @ L_up^T in x2d's dtype, [M, N]."""
    return (x2d @ qw.lr_down.to(x2d.dtype).t()) @ qw.lr_up.to(x2d.dtype).t()


def _dense_forward(x: torch.Tensor, qw: "QuantWeight", bias: torch.Tensor | None) -> torch.Tensor:
    """linear(x, W, bias) from the dequantized weight: with a stabilizer, the residual dequantized and its low-rank
    part as two thin matmuls (no dense fp32 copy of L_up @ L_down per call)."""
    y = nn.functional.linear(x, qw.dequantize(x.dtype, low_rank=False), bias)
    if qw.lr_up is not None:
        y = y + nn.functional.linear(nn.functional.linear(x, qw.lr_down.to(x.dtype)), qw.lr_up.to(x.dtype))
    return y


def _dense_grad_x(g: torch.Tensor, qw: "QuantWeight") -> torch.Tensor:
    """g @ W (grad_x of linear) in g's dtype from the dequantized weight, the stabilizer's part as two thin matmuls."""
    gx = g @ qw.dequantize(g.dtype, low_rank=False)
    if qw.lr_up is not None:
        gx = gx + (g @ qw.lr_up.to(g.dtype)) @ qw.lr_down.to(g.dtype)
    return gx


class _W8A8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, qw: QuantWeight, backward_mode: str):
        _save_qw(ctx, qw)
        ctx.backward_mode = backward_mode
        x2d = x.reshape(-1, x.shape[-1])
        try:
            y = w8a8_forward(x2d, qw, bias)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001  (kernel rejected the shape/layout, ...)
            _warn_w8a8_fallback("forward", e)
            y = nn.functional.linear(x2d, qw.dequantize(x.dtype), bias)
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        qw = _load_qw(ctx)
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        try:
            gx = w8a8_backward_x(g2d, qw, ctx.backward_mode)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _warn_w8a8_fallback("backward", e)
            gx = g2d @ qw.dequantize(grad_out.dtype)
        return gx.reshape(*grad_out.shape[:-1], gx.shape[-1]), None, None, None


class _W8A8LoRAFn(torch.autograd.Function):
    """A W8A8 QuantLinear plus a plain LoRA in one function (fused_lora): y = base(x) + scale * (h down^T) up^T.

    The up projection is added in the forward's rescale pass and the down projection's input gradient in the backward
    GEMM (int8: its epilogue; bf16: an addmm onto it), so the LoRA's [M, N] output and its [M, K] input gradient are
    never tensors of their own. h is the LoRA's input where it is not x (dropout, applied by the caller: autograd
    keeps its mask and a checkpoint's recomputation draws the same one); its gradient then goes back through the
    dropout's own backward, and only the forward is fused. h None: the LoRA reads x and its input gradient is
    folded into grad_x. down [R, K] and up [N, R] are the adapter's parameters (used in x's dtype, gradients in
    their own); bias is the frozen layer's (no gradient)."""

    @staticmethod
    def forward(ctx, x, h, down, up, bias, qw: QuantWeight, backward_mode: str, scale: float):
        x2d = x.reshape(-1, x.shape[-1])
        src = x2d if h is None else h.reshape(-1, h.shape[-1])
        dt = x.dtype
        up_c = up.to(dt)
        hd = nn.functional.linear(src, down.to(dt))  # [M, R]
        try:
            y = w8a8_lora_forward(x2d, qw, bias, hd, up_c, scale)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001  (kernel rejected the shape/layout, ...)
            _warn_w8a8_fallback("forward", e)
            y = nn.functional.linear(x2d, qw.dequantize(dt), bias).addmm_(hd, up_c.t(), alpha=scale)
        _save_qw(ctx, qw, src, hd, down, up)
        ctx.backward_mode, ctx.scale, ctx.has_h = backward_mode, scale, h is not None
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors  # (once: see _load_qw)
        qw = _load_qw(ctx, saved)
        src, hd, down, up = saved[-4:]
        need_x, need_h, need_down, need_up = ctx.needs_input_grad[:4]
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        dt, s = g2d.dtype, ctx.scale
        gh = (g2d @ up.to(dt)).mul_(s) if (need_x or need_h or need_down) else None  # grad wrt h down^T, [M, R]
        grad_up = (g2d.t() @ hd).to(up.dtype).mul_(s) if need_up else None
        grad_down = (gh.t() @ src).to(down.dtype) if need_down else None
        gx = gx_h = None
        if need_x:
            lora = (gh, down.to(dt)) if not ctx.has_h else None
            try:
                gx = w8a8_backward_x(g2d, qw, ctx.backward_mode, lora=lora)
            except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                raise
            except Exception as e:  # noqa: BLE001
                _warn_w8a8_fallback("backward", e)
                gx = g2d @ qw.dequantize(dt)
                if lora is not None:
                    gx.addmm_(*lora)
            gx = gx.reshape(*grad_out.shape[:-1], gx.shape[-1])
        if ctx.has_h and need_h:
            gx_h = (gh @ down.to(dt)).reshape(*grad_out.shape[:-1], down.shape[1])
        return gx, gx_h, grad_down, grad_up, None, None, None, None


# ---------------------------------------------------------------- native NVFP4 (FP4 tensor cores, Blackwell)

_FP4_CAPABLE: dict = {}


def fp4_tensor_cores(device) -> bool:
    """Blackwell (compute capability 10.x / 12.x: B200, RTX 50) multiplies NVFP4 natively; older GPUs do not."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _FP4_CAPABLE:
        _FP4_CAPABLE[idx] = torch.cuda.get_device_capability(idx)[0] >= 10 and hasattr(torch, "float4_e2m1fn_x2")
    return _FP4_CAPABLE[idx]


def quantize_act_nvfp4(x2d: torch.Tensor):
    """NVFP4 of a [M, K] activation (K a multiple of 32): (packed uint8 [M, K/2], swizzled e4m3 block scales,
    fp32 per-tensor scale [1]). Fused triton kernel when available, else quantize_nvfp4."""
    if USE_TRITON and x2d.is_cuda:
        try:
            return _quantize_act_nvfp4_triton(x2d)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_triton("quantize_act_nvfp4", e)
    m = x2d.shape[0]
    g = (x2d.float().abs().amax().clamp(min=1e-12) / (F8_E4M3_MAX * F4_E2M1_MAX)).reshape(1)
    packed, scales, _ = quantize_nvfp4(x2d, g)
    k = x2d.shape[1]
    full = torch.zeros((_roundup(max(m, 1), 128), _ceil_div(k // 16, 4) * 4), dtype=scales.dtype, device=x2d.device)
    full[: scales.shape[0], : scales.shape[1]] = scales  # quantize_nvfp4 pads rows to 16; cuBLAS wants 128
    return packed[:m], full, g


def nvfp4_native_supported(x: torch.Tensor, qw: "QuantWeight") -> bool:
    if qw.fmt != "nvfp4" or not x.is_cuda or not qw.qdata.is_cuda or not fp4_tensor_cores(x.device):
        return False
    k = x.shape[-1]
    return k % 32 == 0 and qw.qdata.shape[1] * 2 == k


_NVFP4_WARNED = False


def _nvfp4_scaled_mm(a, a_scales, a_g, b, b_scales, b_g, n: int, dtype) -> torch.Tensor:
    """(a x b^T)[:, :n] * a_g * b_g in `dtype` on the FP4 tensor cores (torch._scaled_mm, block scales): a [M, K/2]
    and b [>= n, K/2] packed e2m1 with swizzled e4m3 16-block scales, a_g and b_g their fp32 per-tensor scales."""
    y = torch._scaled_mm(a.view(torch.float4_e2m1fn_x2), b.view(torch.float4_e2m1fn_x2).t(),
                         scale_a=a_scales.view(-1), scale_b=b_scales.view(-1), out_dtype=dtype)
    return y[:, :n] * (a_g * b_g).to(y.dtype)


def _nvfp4_unpack(packed: torch.Tensor, scales: torch.Tensor, rows: int) -> torch.Tensor:
    """The fp32 values [rows, K] of packed e2m1 codes [>= rows, K/2] with swizzled e4m3 16-block scales (no per-tensor
    scale): e2m1 * block scale, exact in fp32."""
    p = packed[:rows]
    p = p if p.dtype == torch.uint8 else p.view(torch.uint8)
    k = p.shape[1] * 2
    codes = torch.stack([p >> 4, p & 0x0F], dim=-1).reshape(rows, k).long()
    vals = _E2M1_LUT.to(p.device, torch.float32)[codes]
    bs = from_blocked(scales, _roundup(max(scales.shape[0], 1), 128), _ceil_div(k // 16, 4) * 4)
    return (vals.reshape(rows, k // 16, 16) * bs[:rows, : k // 16].float().unsqueeze(-1)).reshape(rows, k)


def _nvfp4_mm_eager(a, a_scales, a_g, b, b_scales, b_g, n: int, dtype) -> torch.Tensor:
    """_nvfp4_scaled_mm's maths in PyTorch on any device (the CPU tests' stand-in for the FP4 tensor cores, and the
    triton GEMM's reference): both operands decoded exactly (e2m1 * e4m3 block scale), multiplied in fp32, times
    a_g * b_g, rounded once to `dtype`."""
    y = _nvfp4_unpack(a, a_scales, a.shape[0]) @ _nvfp4_unpack(b, b_scales, n).t()
    return (y * (a_g.float() * b_g.float())).to(dtype)


def nvfp4_forward(x2d: torch.Tensor, qw: "QuantWeight", bias: torch.Tensor | None) -> torch.Tensor:
    """x2d [M, K] -> [M, N] in x2d.dtype: activations quantized to NVFP4, multiplied with the stored NVFP4 weight on
    the FP4 tensor cores (torch._scaled_mm, block scales), then scaled by both per-tensor scales; a stabilizer's
    low-rank part added in x2d's dtype."""
    a, a_scales, a_g = quantize_act_nvfp4(x2d)
    y = _nvfp4_scaled_mm(a, a_scales, a_g, qw.qdata, qw.scale, qw.scale2, qw.orig_shape[0], x2d.dtype)
    if qw.lr_up is not None:
        y = y + _low_rank_out(x2d, qw)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y


_SR_CALLS = itertools.count(1)  # seeds for the stochastic rounding of gradients (own stream: no global RNG use)


# ---- W^T of a stored NVFP4 weight, requantized for the fp4 backward
#
# The fp4 backward multiplies grad_out [M, N] by W [N, K] on the FP4 tensor cores, which take both operands with their
# 16-blocks along N: W^T [K, N] quantized per row. Its definition (the unfused path, and what every faster path must
# reproduce bit for bit): W dequantized to the grad dtype, transposed, quantized to nearest by the activation quantizer.
# Its per-tensor scale is amax|W^T| / (448 * 6) of those dequantized values, a property of the weight alone, so it is
# kept per weight (_WT_CACHE) instead of being re-reduced every call. nvfp4_backward_cache keeps the whole W^T.
_WT_CACHE = None  # torch.utils.weak.WeakIdKeyDictionary: stored qdata tensor -> entry (made on first use)
_WT_LOCK = threading.Lock()  # data-parallel replicas run their backward in threads


def _wt_kernel_takes(qw: "QuantWeight", dtype) -> bool:
    """Whether the fused W^T kernel takes this weight (else the unfused path runs; not a kernel failure)."""
    n, k = qw.orig_shape
    p = qw.qdata
    return (qw.fmt == "nvfp4" and dtype in (torch.bfloat16, torch.float16, torch.float32) and n > 0 and k > 0
            and k % 16 == 0 and n % 16 == 0 and p.dim() == 2 and p.shape[1] * 2 == k and p.shape[0] >= n
            and p.stride(1) == 1 and qw.scale.is_contiguous() and qw.scale2 is not None)


def _disable_nvfp4_wt_triton(exc: Exception) -> None:
    global USE_TRITON_NVFP4_WT
    if USE_TRITON_NVFP4_WT:
        USE_TRITON_NVFP4_WT = False
        log.warning("triton W^T requantization kernel failed (%s: %s); the fp4 backward dequantizes and transposes "
                    "the weight instead", type(exc).__name__, exc)


def _nvfp4_weight_t_unfused(qw: "QuantWeight", dtype):
    """The definition: dequantize (dtype), transpose, quantize to nearest (fused activation kernel where triton runs,
    else the eager quantizer)."""
    wt = qw.dequantize(dtype, low_rank=False).t().contiguous()  # (a stabilizer's part is added beside the GEMM)
    if USE_TRITON and wt.is_cuda:
        return _quantize_act_nvfp4_triton(wt)
    return quantize_act_nvfp4(wt)


def _nvfp4_weight_t_eager(qw: "QuantWeight", dtype):
    """The fused kernel's maths in PyTorch, written from the stored codes and scales (not through dequantize /
    quantize_nvfp4), as the CPU check that the fused route equals the definition: every W value is
    e2m1 * (block scale * per-tensor scale) in fp32 rounded to `dtype`; W^T's per-tensor scale is the amax of those
    over 2688; each 16-block along N gets the e4m3 scale amax / 6 / g (to nearest, ties even, at most 448) and its
    values round to the nearest e2m1 value (ties to the even code)."""
    n, k = qw.orig_shape
    packed = qw.qdata[:n]
    packed = packed if packed.dtype == torch.uint8 else packed.view(torch.uint8)
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(n, -1)[:, :k].long()
    vals = _E2M1_LUT.to(packed.device, torch.float32)[codes]
    bs = from_blocked(qw.scale, qw.qdata.shape[0], qw.qdata.shape[1] * 2 // 16)[:n, : k // 16].float()
    s = bs * qw.scale2.float().reshape(())
    w = (vals.reshape(n, k // 16, 16) * s.unsqueeze(-1)).reshape(n, k).to(dtype).float()
    wt = w.t().reshape(k, n // 16, 16)  # W^T in 16-blocks along N
    g = (wt.abs().amax().clamp(min=1e-12) / (F8_E4M3_MAX * F4_E2M1_MAX)).reshape(1)
    # as the eager definition (quantize_act_nvfp4 -> quantize_nvfp4) rounds: its blocks use the per-tensor scale clamped
    # to 1e-12 while the returned scale is not (they differ only for amax < 2.688e-9); the triton kernels use g as is
    gb = g.clamp(min=1e-12)
    s8 = (wt.abs().amax(-1) / F4_E2M1_MAX / gb).clamp(max=F8_E4M3_MAX).to(torch.float8_e4m3fn)
    total = gb * s8.float()
    v = torch.where(total.unsqueeze(-1) == 0, torch.zeros_like(wt),
                    (wt / torch.where(total == 0, torch.ones_like(total), total).unsqueeze(-1)).clamp(-6.0, 6.0))
    a = v.abs()
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=a.device)
    code = (a.unsqueeze(-1) > mids).sum(-1)  # the number of midpoints below: the nearest code, ties to the lower
    tie = (a.unsqueeze(-1) == mids).any(-1)
    code = torch.where(tie & (code % 2 == 1), code + 1, code).clamp(max=7) | torch.where(v < 0, 8, 0)
    code = code.reshape(k, n).to(torch.uint8)
    q = (code[:, 0::2] << 4) | code[:, 1::2]
    scales = torch.zeros((_roundup(max(k, 1), 128), _ceil_div(n // 16, 4) * 4), dtype=torch.float8_e4m3fn,
                         device=q.device)
    blocked = to_blocked(s8)
    scales[: blocked.shape[0], : blocked.shape[1]] = blocked
    return q, scales, g


def _wt_fingerprint(qw: "QuantWeight"):
    """What must be unchanged for a kept W^T (or its scale) to still be this weight's: the storage and in-place
    version of the codes, the block scales and the per-tensor scale. None: do not keep anything (no version counter,
    e.g. an inference tensor). The entry is keyed on the codes tensor object itself and also holds the identity of the
    two scale tensors (_wt_valid): a freed scale tensor whose memory another one reuses has the same data_ptr and
    version 0, but is another object.

    In-place writes that do not bump the version (`t.data = ...`) are not seen. No code in RulZ writes a quantized
    weight's buffers that way: block swap, the Wan 2.2 expert pair and Module.to put new tensors into `_buffers`, a
    fine-tune builds new QuantLinear modules, the loaders use load_state_dict(assign=True) (new tensors) and `.data =`
    appears only on parameters (adapters, norm weights, block swap's frozen parameters), never on these buffers."""
    try:
        return tuple((t.data_ptr(), t._version, t.device) for t in (qw.qdata, qw.scale, qw.scale2)) + (qw.orig_shape,)
    except Exception:  # noqa: BLE001
        return None


def _wt_valid(e: dict | None, qw: "QuantWeight", fp) -> bool:
    return (e is not None and e["key"] == fp and e["scale"]() is qw.scale and e["scale2"]() is qw.scale2)


def _wt_entry(qw: "QuantWeight", fp) -> dict | None:
    with _WT_LOCK:
        e = _WT_CACHE.get(qw.qdata) if _WT_CACHE is not None else None
        return e if _wt_valid(e, qw, fp) else None


def _wt_lookup(qw: "QuantWeight", fp, dtype):
    """(kept W^T for `dtype` or None, kept per-tensor scale for `dtype` or None), read together under the lock (a
    drop from another thread cannot change them between the two reads)."""
    with _WT_LOCK:
        e = _WT_CACHE.get(qw.qdata) if _WT_CACHE is not None else None
        if not _wt_valid(e, qw, fp):
            return None, None
        wt = e["wt"]
        return (wt[1] if wt is not None and wt[0] == dtype else None), e["g"].get(dtype)


def _wt_store(qw: "QuantWeight", fp, dtype, out, keep: bool) -> None:
    global _WT_CACHE
    with _WT_LOCK:
        if _WT_CACHE is None:
            from torch.utils.weak import WeakIdKeyDictionary
            _WT_CACHE = WeakIdKeyDictionary()  # an entry goes when its weight's codes tensor does
        e = _WT_CACHE.get(qw.qdata)
        if not _wt_valid(e, qw, fp):
            e = _WT_CACHE[qw.qdata] = {"key": fp, "scale": weakref.ref(qw.scale), "scale2": weakref.ref(qw.scale2),
                                       "g": {}, "wt": None}
        e["g"][dtype] = out[2]
        if keep:  # one kept copy per weight, for the grad dtype the backward actually uses (the latest one asked)
            e["wt"] = (dtype, out)


@_no_compile
def nvfp4_weight_t(qw: "QuantWeight", dtype, keep: bool = False):
    """W^T [K, N] of an NVFP4 weight requantized along N for the fp4 backward: (packed uint8 [K, N/2], swizzled e4m3
    block scales, fp32 per-tensor scale [1]), bit-identical to _nvfp4_weight_t_unfused. One fused kernel from the stored
    codes where triton runs (no dequantized or transposed copy), with the per-tensor scale computed once per weight
    and grad dtype. keep (nvfp4_backward_cache): also keep the result for the next calls (about half a byte per
    weight), until the weight's tensors change or go."""
    fp = _wt_fingerprint(qw)
    kept, g = _wt_lookup(qw, fp, dtype) if fp is not None else (None, None)
    if kept is not None:
        return kept
    out = None
    if USE_TRITON and USE_TRITON_NVFP4_WT and qw.qdata.is_cuda and _wt_kernel_takes(qw, dtype):
        try:
            out = _nvfp4_weight_t_triton(qw, dtype, g)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as ex:  # noqa: BLE001  (a kernel failure: compile, launch)
            _disable_nvfp4_wt_triton(ex)
    if out is None:
        out = _nvfp4_weight_t_unfused(qw, dtype)
    if fp is not None:
        _wt_store(qw, fp, dtype, out, keep)
    return out


def nvfp4_backward_cache_bytes(qw: "QuantWeight") -> int:
    """GPU bytes nvfp4_backward_cache keeps for one weight: W^T's codes and its padded block scales."""
    n, k = qw.orig_shape
    return k * n // 2 + _roundup(max(k, 1), 128) * _ceil_div(n // 16, 4) * 4


def nvfp4_weight_t_fusable(qw: "QuantWeight") -> bool:
    """Whether a layer with this weight takes the fp4 backward on its device: the native forward's own condition
    (nvfp4_native_supported: CUDA, FP4 tensor cores, K % 32, codes [*, K / 2]) and the fp4 backward's
    (nvfp4_backward_fp4_supported: triton, N % 32, K % 16)."""
    n, k = qw.orig_shape
    return (qw.fmt == "nvfp4" and qw.qdata.is_cuda and USE_TRITON and fp4_tensor_cores(qw.qdata.device)
            and k % 32 == 0 and qw.qdata.shape[1] * 2 == k and n % 32 == 0)


def build_nvfp4_backward_caches(model: nn.Module, trained_blocks=None, dtype=None) -> tuple[int, int]:
    """nvfp4_backward_cache: build the kept W^T of every nvfp4 QuantLinear in `model` that has the option on and takes
    the fp4 backward, now (before the memory is measured for the kept blocks, so the measurement counts it).
    trained_blocks: indices of model.layers that run a backward (checkpointing.trained_block_indices); layers elsewhere
    never run one here, so the option is turned off on them (no copy now, none built later). dtype: the gradients'
    dtype (default: each layer's compute dtype); a layer whose backward sees another one replaces its copy then.
    Returns (layers, bytes)."""
    allowed = None
    if trained_blocks is not None and isinstance(getattr(model, "layers", None), nn.ModuleList):
        allowed = {id(m) for i in trained_blocks for m in model.layers[i].modules()}
    n_layers = n_bytes = 0
    for m in model.modules():
        if not (isinstance(m, QuantLinear) and m.fmt == "nvfp4" and m.nvfp4_backward_cache):
            continue
        if allowed is not None and id(m) not in allowed:
            m.nvfp4_backward_cache = False  # no backward through this layer: nothing to keep
            continue
        qw = m.qw
        if not (m.nvfp4_matmul and nvfp4_weight_t_fusable(qw)):
            continue  # (without the native matmul there is no fp4 backward to use it)
        nvfp4_weight_t(qw, dtype or m.compute_dtype, keep=True)
        n_layers += 1
        n_bytes += nvfp4_backward_cache_bytes(qw)
    return n_layers, n_bytes


def drop_nvfp4_backward_caches(model: nn.Module) -> int:
    """Turn nvfp4_backward_cache off on every layer of `model` and let its kept W^T copies go (after running out of
    memory). Returns the number of kept copies let go."""
    n = 0
    for m in model.modules():
        if isinstance(m, QuantLinear) and m.fmt == "nvfp4":
            m.nvfp4_backward_cache = False
            with _WT_LOCK:
                e = _WT_CACHE.get(m.qdata) if _WT_CACHE is not None else None
                if e is not None and e["wt"] is not None:
                    e["wt"] = None
                    n += 1
    return n


def nvfp4_backward_fp4(g2d: torch.Tensor, qw: "QuantWeight", keep_wt: bool = False) -> torch.Tensor:
    """grad_x [M, K] = grad_out [M, N] @ W [N, K] on the FP4 tensor cores. Both operands need their 16-blocks along N:
    grad_out is quantized per row with stochastic rounding (unbiased), and W is requantized transposed (W^T [K, N]
    quantized per row, round to nearest; nvfp4_weight_t) on the fly, or kept per layer with keep_wt
    (nvfp4_backward_cache: another half byte per weight). A stabilizer's part (g @ L_up) @ L_down is added in bf16."""
    k = qw.orig_shape[1]
    wt_q, wt_s, wt_g = nvfp4_weight_t(qw, g2d.dtype, keep=keep_wt)
    g_q, g_s, g_g = _quantize_act_nvfp4_triton(g2d, stochastic=True, seed=_sr_seed())
    gx = _nvfp4_scaled_mm(g_q, g_s, g_g, wt_q, wt_s, wt_g, k, g2d.dtype)
    if qw.lr_up is not None:
        gx = gx + (g2d @ qw.lr_up.to(g2d.dtype)) @ qw.lr_down.to(g2d.dtype)
    return gx


def _sr_seed() -> int:
    """A fresh seed for the stochastic rounding of one gradient."""
    return (next(_SR_CALLS) * 2654435761) % 2147483647


def nvfp4_backward_fp4_supported(g2d: torch.Tensor, qw: "QuantWeight") -> bool:
    return USE_TRITON and fp4_tensor_cores(g2d.device) and g2d.shape[1] % 32 == 0 and qw.orig_shape[1] % 16 == 0


class _NVFP4LinearFn(torch.autograd.Function):
    """Forward on the FP4 tensor cores (W4A4). Backward "bf16": exact against the stored weight (dequantized to the
    grad's dtype by the fused kernel), as the int8 layers' default; "fp4": on the FP4 tensor cores too
    (nvfp4_backward_fp4), faster but approximate."""

    @staticmethod
    def forward(ctx, x, bias, qw: QuantWeight, backward_mode: str = "bf16", keep_wt: bool = False):
        global _NVFP4_WARNED
        _save_qw(ctx, qw)
        ctx.backward_mode = backward_mode
        ctx.keep_wt = keep_wt
        x2d = x.reshape(-1, x.shape[-1])
        try:
            y = nvfp4_forward(x2d, qw, bias)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            if not _NVFP4_WARNED:
                _NVFP4_WARNED = True
                log.warning("native nvfp4 matmul failed (%s: %s); dequantizing instead for this call",
                            type(e).__name__, e)
            y = _dense_forward(x2d, qw, bias)
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        global _NVFP4_WARNED
        qw = _load_qw(ctx)
        if ctx.backward_mode == "fp4":
            g2d = grad_out.reshape(-1, grad_out.shape[-1])
            if nvfp4_backward_fp4_supported(g2d, qw):
                try:
                    gx = nvfp4_backward_fp4(g2d, qw, keep_wt=ctx.keep_wt)
                    return gx.reshape(*grad_out.shape[:-1], gx.shape[-1]), None, None, None, None
                except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                    raise
                except Exception as e:  # noqa: BLE001
                    if not _NVFP4_WARNED:
                        _NVFP4_WARNED = True
                        log.warning("fp4 backward failed (%s: %s); exact bf16 backward instead for this call",
                                    type(e).__name__, e)
        return _dense_grad_x(grad_out, qw), None, None, None, None


# ---- nvfp4_fused_lora: a plain LoRA (and the stabilizer) folded into a native nvfp4 layer's FP4 path


def _disable_nvfp4_proj_triton(exc: Exception) -> None:
    global USE_TRITON_NVFP4_PROJ
    if USE_TRITON_NVFP4_PROJ:
        USE_TRITON_NVFP4_PROJ = False
        log.warning("triton nvfp4 quantize + down projection kernel failed (%s: %s); nvfp4_fused_lora quantizes the "
                    "activations and takes the down projection as two passes", type(exc).__name__, exc)


def _disable_nvfp4_gemm_triton(why: str) -> None:
    global USE_TRITON_NVFP4_GEMM
    if USE_TRITON_NVFP4_GEMM:
        USE_TRITON_NVFP4_GEMM = False
        log.warning("triton FP4 GEMM %s; nvfp4_fused_lora uses torch._scaled_mm and adds the up projection with one "
                    "matmul for the rest of the run", why)


def quantize_act_nvfp4_proj(x2d: torch.Tensor, p_rk: torch.Tensor, stochastic: bool = False, seed: int = 0):
    """(NVFP4 of x2d as quantize_act_nvfp4 / _quantize_act_nvfp4_triton(stochastic) makes it, x2d @ p_rk^T in x2d's
    dtype): one triton pass over x2d where it runs (bf16 / fp16, rank <= _PROJ_MAX_R), else the quantization and one
    matmul. p_rk [R, K] in x2d's dtype (a transposed view is fine). Stochastic rounding needs triton (the caller
    checks: nvfp4_backward_fp4_supported)."""
    if (USE_TRITON and USE_TRITON_NVFP4_PROJ and _lora_kernel_device(x2d) and x2d.dtype in (torch.bfloat16,
            torch.float16) and p_rk.dtype == x2d.dtype and x2d.shape[1] % 16 == 0 and p_rk.shape[1] == x2d.shape[1]
            and max(16, 1 << max(p_rk.shape[0] - 1, 0).bit_length()) <= _PROJ_MAX_R):  # (else not a kernel failure)
        try:
            return _quantize_act_nvfp4_proj_triton(x2d, p_rk, stochastic, seed)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_nvfp4_proj_triton(e)
    q = _quantize_act_nvfp4_triton(x2d, stochastic=True, seed=seed) if stochastic else quantize_act_nvfp4(x2d)
    return (*q, x2d @ p_rk.t())


def _nvfp4_gemm_unfused(a, a_scales, a_g, b, b_scales, b_g, n: int, dtype, bias=None, lr=None) -> torch.Tensor:
    """nvfp4_gemm as torch._scaled_mm (_nvfp4_scaled_mm), the bias and one addmm for the low-rank term."""
    y = _nvfp4_scaled_mm(a, a_scales, a_g, b, b_scales, b_g, n, dtype)
    if bias is not None:
        y = y + bias.to(dtype)
    if lr is not None:
        y = y.addmm_(lr[0], lr[1].t())
    return y


@_no_compile  # (its first-call check reads a value back and keeps per-process state: run eagerly)
def nvfp4_gemm(a, a_scales, a_g, b, b_scales, b_g, n: int, dtype, bias=None, lr=None,
               check: str | None = None) -> torch.Tensor:
    """(a x b^T)[:, :n] * a_g * b_g (+ bias) (+ h @ l^T) in `dtype`, lr = (h [M, R], l [n, R]) in `dtype`: a and b
    packed NVFP4 as quantize_act_nvfp4 / the stored weight / nvfp4_weight_t hold them. The triton GEMM (one store of
    the [M, n] output, the low-rank term and the bias in its epilogue) where it runs, else torch._scaled_mm + addmm.
    check: the direction ("forward" / "backward"); its first triton call is compared with the torch._scaled_mm result
    and the kernel is turned off if they disagree by more than NVFP4_GEMM_CHECK_TOL (relative to the largest value)."""
    if USE_TRITON and USE_TRITON_NVFP4_GEMM and _lora_kernel_device(a):
        try:
            out = _nvfp4_gemm_triton(a, a_scales, a_g, b, b_scales, b_g, n, dtype, bias, lr)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001
            _disable_nvfp4_gemm_triton(f"failed ({type(e).__name__}: {e})")
        else:
            if check is None or check in _NVFP4_GEMM_CHECKED:
                return out
            def rel(o, r):
                return ((o.float() - r.float()).abs().max() / r.float().abs().max().clamp_min(1e-30)).item() \
                    if r.numel() else 0.0

            try:
                ref = _nvfp4_gemm_unfused(a, a_scales, a_g, b, b_scales, b_g, n, dtype, bias, lr)
                err = rel(out, ref)
                if bias is not None or lr is not None:  # the FP4 product alone too: a bias or a large low-rank term
                    err = max(err, rel(_nvfp4_gemm_triton(a, a_scales, a_g, b, b_scales, b_g, n, dtype, None, None),
                                       _nvfp4_gemm_unfused(a, a_scales, a_g, b, b_scales, b_g, n, dtype)))  # could hide it
            except torch.OutOfMemoryError:
                raise
            except Exception as e:  # noqa: BLE001  (no reference to compare with: use the reference path from now on)
                _disable_nvfp4_gemm_triton(f"could not be checked against torch._scaled_mm ({type(e).__name__}: {e})")
                return _nvfp4_gemm_unfused(a, a_scales, a_g, b, b_scales, b_g, n, dtype, bias, lr)
            if err <= NVFP4_GEMM_CHECK_TOL:  # (NaN fails it too)
                _NVFP4_GEMM_CHECKED.add(check)
                log.info("triton FP4 GEMM (%s) matches torch._scaled_mm (relative error %.2e)", check, err)
                return out
            _disable_nvfp4_gemm_triton(f"disagrees with torch._scaled_mm on its first {check} call (relative error "
                                       f"{err:.3g} > {NVFP4_GEMM_CHECK_TOL:.3g})")
            return ref
    return _nvfp4_gemm_unfused(a, a_scales, a_g, b, b_scales, b_g, n, dtype, bias, lr)


def _lr_cat(qw: "QuantWeight", down: torch.Tensor, up: torch.Tensor, scale: float, dt):
    """The low-rank factors one fused LoRA call multiplies, in dt: down_c [r + R, K] = [L_down; down] and up_c
    [N, r + R] = [L_up | scale * up] (the stabilizer's rank r first; without one, the LoRA's alone)."""
    up_l = (up * scale).to(dt)
    if qw.lr_up is None:
        return down.to(dt), up_l
    return torch.cat([qw.lr_down.to(dt), down.to(dt)]), torch.cat([qw.lr_up.to(dt), up_l], 1)


def nvfp4_lora_forward(x2d: torch.Tensor, qw: "QuantWeight", bias: torch.Tensor | None, down_c: torch.Tensor,
                       up_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(y, hd): y = nvfp4_forward(x2d, residual weight, bias) + hd @ up_c^T with hd = x2d @ down_c^T [M, r + R]: the
    activations' NVFP4 and hd from one pass, the FP4 GEMM with the up projection and the bias in its epilogue."""
    a, a_s, a_g, hd = quantize_act_nvfp4_proj(x2d, down_c)
    y = nvfp4_gemm(a, a_s, a_g, qw.qdata, qw.scale, qw.scale2, qw.orig_shape[0], x2d.dtype, bias, (hd, up_c),
                   check="forward")
    return y, hd


def nvfp4_lora_backward_fp4(g2d: torch.Tensor, qw: "QuantWeight", down_c: torch.Tensor, up_c: torch.Tensor,
                            keep_wt: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """(grad_x, gu) of the fp4 backward with the low-rank terms fused: gu = g2d @ up_c [M, r + R] taken in the pass that
    quantizes grad_out (stochastic rounding, as nvfp4_backward_fp4), and grad_x = g2d @ R (FP4 GEMM on the requantized
    W^T of the residual) + gu @ down_c in that GEMM's epilogue."""
    k = qw.orig_shape[1]
    wt_q, wt_s, wt_g = nvfp4_weight_t(qw, g2d.dtype, keep=keep_wt)
    g_q, g_s, g_g, gu = quantize_act_nvfp4_proj(g2d, up_c.t(), stochastic=True, seed=_sr_seed())
    gx = nvfp4_gemm(g_q, g_s, g_g, wt_q, wt_s, wt_g, k, g2d.dtype, None, (gu, down_c.t()), check="backward")
    return gx, gu


_NVFP4_LORA_WARNED = False


def _warn_nvfp4_lora_fallback(stage: str, exc: Exception) -> None:
    global _NVFP4_LORA_WARNED
    if not _NVFP4_LORA_WARNED:
        _NVFP4_LORA_WARNED = True
        log.warning("nvfp4 fused LoRA %s failed (%s: %s); dequantized matmul instead for this call", stage,
                    type(exc).__name__, exc)


class _NVFP4LoRAFn(torch.autograd.Function):
    """A native-FP4 nvfp4 QuantLinear plus a plain LoRA in one function (nvfp4_fused_lora):
    y = x R^T + (x [L_down; down]^T) [L_up | scale up]^T + bias, R the 4-bit residual and L_up L_down the stabilizer
    (absent: the LoRA's factors alone). The two down projections are one matmul taken in the pass that quantizes x to
    NVFP4, the two up projections one matmul added in the FP4 GEMM's epilogue with the bias (nvfp4_lora_forward); the
    backward's grad_x the same way on W^T ("fp4") or exactly against the dequantized residual ("bf16"). As _W8A8LoRAFn:
    the weight goes through _save_qw (checkpointing and block swap), down [R, K] and up [N, R] are the adapter's
    parameters (used in x's dtype, gradients in their own), bias is the frozen layer's (no gradient), and a failed
    call falls back to the dequantized weight with one warning. No dropout: the caller runs the plain path then."""

    @staticmethod
    def forward(ctx, x, down, up, bias, qw: QuantWeight, backward_mode: str, scale: float, keep_wt: bool = False):
        x2d = x.reshape(-1, x.shape[-1])
        dt = x.dtype
        down_c, up_c = _lr_cat(qw, down, up, scale, dt)
        try:
            y, hd = nvfp4_lora_forward(x2d, qw, bias, down_c, up_c)
        except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
            raise
        except Exception as e:  # noqa: BLE001  (kernel rejected the shape/layout, ...)
            _warn_nvfp4_lora_fallback("forward", e)
            hd = x2d @ down_c.t()
            y = nn.functional.linear(x2d, qw.dequantize(dt, low_rank=False), bias).addmm_(hd, up_c.t())
        _save_qw(ctx, qw, x2d, hd, down, up)
        ctx.backward_mode, ctx.scale, ctx.keep_wt = backward_mode, scale, keep_wt
        return y.reshape(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors  # (once: see _load_qw)
        qw = _load_qw(ctx, saved)
        src, hd, down, up = saved[-4:]
        need_x, need_down, need_up = ctx.needs_input_grad[:3]
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        dt, s = g2d.dtype, ctx.scale
        r = 0 if qw.lr_up is None else qw.lr_up.shape[1]
        down_c, up_c = _lr_cat(qw, down, up, s, dt)
        gx = gu = None
        if need_x and ctx.backward_mode == "fp4" and nvfp4_backward_fp4_supported(g2d, qw):
            try:
                gx, gu = nvfp4_lora_backward_fp4(g2d, qw, down_c, up_c, ctx.keep_wt)
            except torch.OutOfMemoryError:  # never a kernel problem: the caller frees memory and retries
                raise
            except Exception as e:  # noqa: BLE001
                _warn_nvfp4_lora_fallback("fp4 backward", e)
                gx = gu = None
        if gu is None and (need_x or need_down):
            gu = g2d @ up_c  # [g L_up | scale g up]: the second part is the grad wrt h = x down^T
        if need_x and gx is None:  # exact: the residual dequantized to the grad dtype, the low-rank terms as one addmm
            gx = (g2d @ qw.dequantize(dt, low_rank=False)).addmm_(gu, down_c)
        grad_up = (g2d.t() @ hd[:, r:]).to(up.dtype).mul_(s) if need_up else None
        grad_down = (gu[:, r:].t() @ src).to(down.dtype) if need_down else None
        if gx is not None:
            gx = gx.reshape(*grad_out.shape[:-1], gx.shape[-1])
        return gx, grad_down, grad_up, None, None, None, None, None


class _QuantLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, qw: QuantWeight):
        _save_qw(ctx, qw)
        return _dense_forward(x, qw, bias)

    @staticmethod
    def backward(ctx, grad_out):
        return _dense_grad_x(grad_out, _load_qw(ctx)), None, None


class QuantLinear(nn.Module):
    """Frozen Linear whose weight is stored quantized.

    int8 / int8_convrot: W8A8 via torch._int_mm when `int8_matmul` is on (default from set_int8_defaults);
    `int8_backward` picks the exact bf16 backward or the int8 one. nvfp4 (and CPU / rejected shapes):
    the weight is dequantized per forward and again per backward.
    """

    def __init__(self, qw: QuantWeight, bias: torch.Tensor | None, compute_dtype=torch.bfloat16,
                 int8_matmul: bool | None = None, int8_backward: str | None = None):
        super().__init__()
        self.fmt = qw.fmt
        self.group = qw.group
        self.orig_shape = tuple(qw.orig_shape)
        self.out_features, self.in_features = self.orig_shape
        self.compute_dtype = compute_dtype
        self.int8_matmul = DEFAULT_INT8_MATMUL if int8_matmul is None else bool(int8_matmul)
        self.int8_backward = DEFAULT_INT8_BACKWARD if int8_backward is None else int8_backward
        self.nvfp4_matmul = DEFAULT_NVFP4_MATMUL
        self.nvfp4_backward = DEFAULT_NVFP4_BACKWARD
        self.nvfp4_backward_cache = False  # fp4 backward: keep W^T requantized (configure_nvfp4(cache=...))
        if self.int8_backward not in INT8_BACKWARDS:
            raise ValueError(f"int8_backward must be one of {INT8_BACKWARDS}, got {self.int8_backward!r}")
        self.register_buffer("qdata", qw.qdata)
        self.register_buffer("scale", qw.scale)
        self.register_buffer("scale2", qw.scale2 if qw.scale2 is not None else torch.zeros(0))
        # the nvfp4 stabilizer's bf16 factors (None without one: no buffer then). Buffers, so .to(), block swap,
        # model splits and replicas move them with the codes
        self.register_buffer("lr_up", qw.lr_up)
        self.register_buffer("lr_down", qw.lr_down)
        if bias is not None:
            self.register_buffer("bias", bias.to(compute_dtype))
        else:
            self.bias = None

    @property
    def qw(self) -> QuantWeight:
        return QuantWeight(self.fmt, self.qdata, self.scale, self.scale2 if self.scale2.numel() else None,
                           self.orig_shape, self.group, self.lr_up, self.lr_down)

    def set_weight(self, qw: QuantWeight) -> None:
        """Replace the stored weight (same format and shape) with `qw`: codes, scales and stabilizer together."""
        if qw.fmt != self.fmt or tuple(qw.orig_shape) != self.orig_shape:
            raise ValueError(f"set_weight: {qw.fmt} {tuple(qw.orig_shape)} for a {self.fmt} {self.orig_shape} layer")
        self.qdata, self.scale = qw.qdata, qw.scale
        self.scale2 = qw.scale2 if qw.scale2 is not None else torch.zeros(0, device=qw.scale.device)
        self.lr_up, self.lr_down = qw.lr_up, qw.lr_down

    @property
    def weight(self):  # for code that only inspects .weight.dtype / .device
        return self.qdata.new_zeros(0, dtype=self.compute_dtype)

    def dequantized(self, dtype=None) -> torch.Tensor:
        return self.qw.dequantize(dtype or self.compute_dtype)

    def uses_w8a8(self, x: torch.Tensor) -> bool:
        return self.int8_matmul and w8a8_supported(x, self.qw)

    def uses_native_fp4(self, x: torch.Tensor) -> bool:
        return self.nvfp4_matmul and nvfp4_native_supported(x, self.qw)

    def forward_lora(self, x, h, down, up, scale: float):
        """forward(x) + scale * (h down^T) up^T with the LoRA folded into this layer's W8A8 kernels (fused_lora,
        _W8A8LoRAFn). h: the LoRA's input where it is not x itself (dropout), else None. The caller checks
        uses_w8a8(x)."""
        return _W8A8LoRAFn.apply(x, h, down, up, self.bias, self.qw, self.int8_backward, float(scale))

    def forward_lora_nvfp4(self, x, down, up, scale: float):
        """forward(x) + scale * (x down^T) up^T with the LoRA (and the stabilizer) folded into this layer's native FP4
        path (nvfp4_fused_lora, _NVFP4LoRAFn). The caller checks uses_native_fp4(x)."""
        return _NVFP4LoRAFn.apply(x, down, up, self.bias, self.qw, self.nvfp4_backward, float(scale),
                                  bool(self.nvfp4_backward_cache))

    def forward(self, x):
        qw = self.qw
        if self.int8_matmul and w8a8_supported(x, qw):
            return _W8A8LinearFn.apply(x, self.bias, qw, self.int8_backward)
        if self.nvfp4_matmul and nvfp4_native_supported(x, qw):
            return _NVFP4LinearFn.apply(x, self.bias, qw, self.nvfp4_backward, self.nvfp4_backward_cache)
        return _QuantLinearFn.apply(x, self.bias, qw)

    def extra_repr(self):
        if self.fmt == "nvfp4":
            mm = ", native fp4 where supported" if self.nvfp4_matmul else ""
            if self.lr_up is not None:
                mm += f", stabilizer rank {self.lr_up.shape[1]}"
        else:
            mm = f", w8a8(backward={self.int8_backward})" if self.int8_matmul else ""
        return f"in={self.in_features}, out={self.out_features}, fmt={self.fmt}, bias={self.bias is not None}{mm}"


def linear_compute_dtype(m: nn.Module) -> torch.dtype:
    d = getattr(m, "compute_dtype", None)
    return d if d is not None else m.weight.dtype


def quantize_module_linears(model: nn.Module, fmt: str, min_dim: int = 1024, log=None,
                            name_filter=None, work_device=None) -> int:
    """Replace eligible nn.Linear modules in-place with QuantLinear. Returns count."""
    if fmt in ("none", "auto", None):
        return 0
    # names only: a list of the modules would keep every float weight in memory until the last one is quantized
    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Linear) and (name_filter is None or name_filter(name))
             and can_quantize(module.weight, fmt, min_dim)]
    count = 0
    for name in names:
        module = model.get_submodule(name)
        qw = quantize_weight(module.weight.data.to(work_device or module.weight.device), fmt)
        ql = QuantLinear(qw, module.bias.data if module.bias is not None else None, module.weight.dtype)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, ql.to(module.weight.device))
        del module
        count += 1
    if log:
        log.info("Quantized %d Linear layers to %s", count, fmt)
    return count


# ---------------------------------------------------------------- ComfyUI file (de)serialization


def parse_comfy_quant(blob: torch.Tensor) -> dict:
    return json.loads(bytes(blob.tolist()).decode("utf-8"))


def quant_weight_from_comfy(meta: dict, weight: torch.Tensor, scale: torch.Tensor,
                            scale2: torch.Tensor | None) -> QuantWeight:
    fmt = meta.get("format")
    if fmt == "int8_tensorwise":
        convrot = bool(meta.get("convrot"))
        scale = scale.float()
        if weight.ndim == 2:  # one scale for the whole tensor or one per row: [out, 1] from here on, as our own int8 has
            rows = weight.shape[0]
            if scale.numel() != 1 and tuple(scale.shape) not in ((rows,), (rows, 1)):
                raise ValueError(f"int8_tensorwise: the scale {tuple(scale.shape)} is neither one value nor one per row "
                                 f"of the weight {tuple(weight.shape)}; this layout is not read")
            scale = scale.reshape(-1, 1).expand(rows, 1).contiguous()
        return QuantWeight("int8_convrot" if convrot else "int8", weight, scale, None,
                           tuple(weight.shape), int(meta.get("convrot_groupsize", 256)))
    if fmt == "nvfp4":
        _note_nvfp4_file()
        shape = meta.get("orig_shape")
        if shape is None:
            shape = (weight.shape[0], weight.shape[1] * 2)
        return QuantWeight("nvfp4", weight, scale, scale2.float(), tuple(shape))
    if fmt in GROUPED_INT_FORMATS:
        raise ValueError(f"ComfyUI quantization format '{fmt}' has grouped scales: read it with its side tensors "
                         "(read_grouped_weight)")
    raise ValueError(f"Unsupported ComfyUI quantization format '{fmt}'. Supported: int8_tensorwise (convrot), nvfp4.")


# ---------------------------------------------------------------- ComfyUI's grouped-scale integer weights (W4A8, W6A8)
# comfy-kitchen's AsymW4A8Int8Layout (comfy_kitchen/tensor/w4a8_packed.py, backends/eager/w4a8_int8.py, 0.2.41): a
# ConvRot int8 weight stored below 8 bits. `weight` is int8 [N, K * bits / 8]: K / 2 bytes of nibbles (the even column
# in the low nibble) and, at 6 bits, K / 4 more bytes holding each code's top 2 bits (column c in byte c // 4 at bit
# 2 * (c % 4)). A 4-bit code indexes the 16-level `weight_codebook` (without one it is the uniform code - 8), a 6-bit
# code is the uniform code - 32; times the fp8 scale of its 16-column group (`weight_s_rel` [N, K / 16]), rounded and
# clamped to +-127, that is the int8 grid ComfyUI's GEMM multiplies with, with `weight_s_channel` [N] as its per-row
# scale and the usual ConvRot rotation. Decoding to that int8 weight on read loses nothing against what ComfyUI
# computes; it holds 8 bits a weight in memory where the file holds 4 or 6.
GROUPED_INT_FORMATS = {"asym_w4a8_int8": 4, "w6a8_int8": 6}
# the side tensors of such a weight: a file reader takes them with their layer, never as parameters of their own
GROUPED_PARTS = (".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".weight_correction")


def unpack_grouped_codes(qdata: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    """The packed storage -> unsigned codes [N, K] (uint8)."""
    packed = qdata.contiguous().view(torch.uint8)
    low = packed[:, : k // 2]
    codes = torch.empty(qdata.shape[0], k, dtype=torch.uint8, device=qdata.device)
    codes[:, 0::2] = low & 0xF
    codes[:, 1::2] = low >> 4
    if bits == 6:
        high = packed[:, k // 2:]
        for j in range(4):
            codes[:, j::4] |= ((high >> (2 * j)) & 0x3) << 4
    return codes


def decode_grouped_int8(qdata: torch.Tensor, s_rel: torch.Tensor, codebook: torch.Tensor | None = None,
                        group_size: int = 16, rows: int = 2048) -> torch.Tensor:
    """A W4A8 / W6A8 weight -> the int8 [N, K] grid it stands for (comfy-kitchen's _dequant_int4_grouped_to_int8),
    `rows` output rows at a time. A uint8 s_rel holds float8_e4m3fn bits."""
    if s_rel.dtype == torch.uint8:  # (some repacks store the fp8 scales as raw bytes)
        s_rel = s_rel.view(torch.float8_e4m3fn)
    if qdata.ndim != 2 or qdata.dtype != torch.int8 or s_rel.ndim != 2 or s_rel.shape[0] != qdata.shape[0]:
        raise ValueError("a grouped-scale weight is int8 [N, K * bits / 8] with scales [N, K / group]")
    n, cols = qdata.shape
    k = s_rel.shape[1] * group_size
    bits = cols * 8 // k if k else 0
    if bits not in (4, 6) or k * bits != cols * 8:
        raise ValueError(f"packed row width {cols} does not match K={k} at 4 or 6 bits")
    if bits == 6 and codebook is not None:
        raise ValueError("6-bit storage is uniform: it has no codebook")
    if codebook is not None and codebook.numel() != 16:
        raise ValueError("a 4-bit codebook has 16 levels")
    levels = codebook.float().reshape(-1) if codebook is not None else None
    out = torch.empty(n, k, dtype=torch.int8)
    for a in range(0, n, rows):
        codes = unpack_grouped_codes(qdata[a:a + rows], k, bits).long()
        values = levels.to(codes.device)[codes] if levels is not None else codes.float() - float(1 << (bits - 1))
        values = values.unflatten(1, (k // group_size, group_size)) * s_rel[a:a + rows].float().unsqueeze(-1)
        out[a:a + rows] = values.flatten(1).round().clamp_(-127, 127).to(torch.int8)
    return out


def quant_weight_from_grouped(meta: dict, weight: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                              codebook: torch.Tensor | None = None) -> QuantWeight:
    """A ComfyUI asym_w4a8_int8 / w6a8_int8 weight as the int8 ConvRot weight it decodes to."""
    fmt = meta.get("format")
    if fmt not in GROUPED_INT_FORMATS:
        raise ValueError(f"not a grouped-scale integer format: {fmt!r}")
    params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
    group = int(meta.get("group_size", params.get("group_size", 16)))
    convrot = int(meta.get("convrot_groupsize", params.get("convrot_groupsize", 256)))
    q = decode_grouped_int8(weight, s_rel, codebook, group)
    if weight.shape[1] * 8 // q.shape[1] != GROUPED_INT_FORMATS[fmt]:
        raise ValueError(f"{fmt}: the packed width {weight.shape[1]} is not {GROUPED_INT_FORMATS[fmt]} bits a weight")
    if s_channel.numel() != q.shape[0] or q.shape[1] % convrot:
        raise ValueError(f"{fmt}: {s_channel.numel()} row scales for {q.shape[0]} rows, or K={q.shape[1]} is not a "
                         f"multiple of the rotation group {convrot}")
    return QuantWeight("int8_convrot", q, s_channel.float().reshape(-1, 1), None, tuple(q.shape), convrot)


def read_grouped_weight(get_tensor, keys, base: str, weight: torch.Tensor, meta: dict, filename: str) -> QuantWeight:
    """quant_weight_from_grouped for layer `base` of an open file: its side tensors read with get_tensor (keys: the
    file's)."""
    if f"{base}.weight_correction" in keys:
        raise ValueError(f"{filename}: {base} carries a w4a8 correction term, which this trainer does not read")
    codebook = get_tensor(f"{base}.weight_codebook") if f"{base}.weight_codebook" in keys else None
    return quant_weight_from_grouped(meta, weight, get_tensor(f"{base}.weight_s_rel"),
                                     get_tensor(f"{base}.weight_s_channel"), codebook)
