"""Row-chunked quantization on load (quant.QUANT_CHUNK_ELEMENTS, after OneTrainer's quantize_int8_tensorwise_chunked):
the same bytes as quantizing the whole weight at once, which the reference copies below still do."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.h3 import convert as C  # noqa: E402


# ---------------------------------------------------------------- the whole-weight versions, as they were before


def ref_quantize_int8(w, convrot, group=256):
    w = w.float()
    if convrot:
        w = Q.rotate_weight(w, group)
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    q = torch.round(w / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


def ref_quantize_nvfp4(w, per_tensor_scale=None):
    w = w.float()
    rows, cols = w.shape
    pr, pc = Q._roundup(rows, 16), Q._roundup(cols, 16)
    if (pr, pc) != (rows, cols):
        w = nn.functional.pad(w, (0, pc - cols, 0, pr - rows))
    if per_tensor_scale is None:
        per_tensor_scale = w.abs().amax() / (Q.F8_E4M3_MAX * Q.F4_E2M1_MAX)
    per_tensor_scale = torch.as_tensor(per_tensor_scale, dtype=torch.float32, device=w.device).clamp(min=1e-12)
    x = w.reshape(pr, -1, 16)
    block_scale = x.abs().amax(dim=-1) / Q.F4_E2M1_MAX
    scaled = (block_scale / per_tensor_scale).clamp(max=Q.F8_E4M3_MAX)
    scaled_fp8 = scaled.to(torch.float8_e4m3fn)
    total = per_tensor_scale * scaled_fp8.float()
    safe = torch.where(total == 0, torch.ones_like(total), total)
    data = (x / safe.unsqueeze(-1)).clamp(-Q.F4_E2M1_MAX, Q.F4_E2M1_MAX)
    data = torch.where((total == 0).unsqueeze(-1), torch.zeros_like(data), data).reshape(pr, pc)
    codes = Q._f32_to_e2m1_codes(data).reshape(-1)
    packed = (codes[::2] << 4 | codes[1::2]).reshape(pr, pc // 2)
    return packed, Q.to_blocked(scaled_fp8), per_tensor_scale


def ref_quantize_weight(w, fmt, group=256):
    w = w.detach()
    if fmt in ("int8", "int8_convrot"):
        convrot = fmt == "int8_convrot" and w.shape[1] % group == 0
        q, s = ref_quantize_int8(w, convrot, group)
        return Q.QuantWeight("int8_convrot" if convrot else "int8", q, s, None, tuple(w.shape), group)
    packed, bs, s2 = ref_quantize_nvfp4(w)
    return Q.QuantWeight("nvfp4", packed, bs, s2, tuple(w.shape))


def same(a: Q.QuantWeight, b: Q.QuantWeight):
    assert (a.fmt, tuple(a.orig_shape), a.group) == (b.fmt, tuple(b.orig_shape), b.group)
    assert a.qdata.dtype == b.qdata.dtype and torch.equal(a.qdata, b.qdata)
    assert a.scale.dtype == b.scale.dtype and torch.equal(a.scale.view(torch.uint8) if a.fmt == "nvfp4" else a.scale,
                                                          b.scale.view(torch.uint8) if b.fmt == "nvfp4" else b.scale)
    assert (a.scale2 is None) == (b.scale2 is None)
    if a.scale2 is not None:
        assert torch.equal(a.scale2, b.scale2)


def weight(rows, cols, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=g) * 0.02
    w[0, :3] = torch.tensor([0.31, -0.29, 0.0])  # outliers, and an exact zero
    return w.to(dtype)


# ---------------------------------------------------------------- chunks


def test_row_chunks_are_balanced_cover_and_bounded():
    assert Q._row_chunks(100, 64, 10**9) == [(0, 100)]  # fits: one chunk, the old code
    assert Q._row_chunks(0, 64, 1000) == []
    assert Q._row_chunks(3, 10**6, 1000) == [(0, 1), (1, 2), (2, 3)]  # a row wider than a chunk: one row each
    for rows, cols, el in [(1000, 3072, 3072 * 64), (1001, 3072, 3072 * 64), (37, 100, 640), (16384, 6144, 16 * 2**20)]:
        ch = Q._row_chunks(rows, cols, el)
        assert ch[0][0] == 0 and ch[-1][1] == rows and all(a[1] == b[0] for a, b in zip(ch, ch[1:]))
        sizes = [j - i for i, j in ch]
        assert max(sizes) - min(sizes) <= 1, sizes  # no short chunk at the end
        assert max(sizes) * cols <= el + cols * 1, (sizes, el)  # about `el` weights a chunk
    assert len(Q._row_chunks(16384, 6144, 16 * 2**20)) == 6  # a Krea 2 feed-forward weight: 6 chunks of ~16M


def test_quantize_reads_one_chunk_at_a_time(monkeypatch):
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", 1024 * 8)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 1024 * 4)
    w = weight(64, 1024)
    for fmt, rows_max in (("int8", 8), ("int8_convrot", 8), ("nvfp4", 4)):
        seen = []

        def read(i, j):
            seen.append((i, j))
            return w[i:j]

        same(Q.quantize_rows(read, 64, 1024, fmt), ref_quantize_weight(w, fmt))
        assert max(j - i for i, j in seen) == rows_max, (fmt, seen)
        if fmt == "nvfp4":  # the largest |w| first, then the blocks: every row read twice
            assert len(seen) == 2 * 64 // rows_max


# ---------------------------------------------------------------- the same bytes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fmt", ["int8", "nvfp4"])
@pytest.mark.parametrize("rows,cols,chunk", [(37, 1024, 1024 * 5), (1, 2048, 64), (300, 2048, 2048 * 7),
                                             (3, 16384, 4096), (1, 1024, 10**9), (130, 48, 48 * 3), (17, 100, 250)])
def test_same_bytes_as_the_whole_weight(monkeypatch, dtype, fmt, rows, cols, chunk):
    """Row counts that do not divide the chunk, single rows, rows wider than a chunk, and (nvfp4) sizes that are not
    multiples of 16, so the padding goes with the last chunk."""
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", chunk)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", chunk)
    w = weight(rows, cols, dtype)
    same(Q.quantize_weight(w, fmt), ref_quantize_weight(w, fmt))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows,cols,chunk", [(200, 4096, 4096 * 64), (1, 4096, 10**9), (3, 1024 * 64, 1024 * 64),
                                             (1000, 2048, 2048 * 300)])
def test_convrot_same_bytes_as_the_whole_weight(monkeypatch, dtype, rows, cols, chunk):
    """With the Hadamard rotation. Its matmul can round differently at a handful of rows (on the CPU below about 150
    matmul rows), which the balanced chunks avoid; these chunks hold 1000+ matmul rows, as every real layer's do."""
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", chunk)
    w = weight(rows, cols, dtype)
    same(Q.quantize_weight(w, "int8_convrot"), ref_quantize_weight(w, "int8_convrot"))


def test_given_per_tensor_scale_and_the_activation_route(monkeypatch):
    """quantize_nvfp4 with a per-tensor scale given (the eager activation quantizer's route) and an all-zero weight."""
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 512)
    x = weight(45, 64, torch.bfloat16)
    g = torch.tensor([0.0123])
    for a, b in zip(Q.quantize_nvfp4(x, g), ref_quantize_nvfp4(x, g)):
        assert torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                           b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b)
    z = torch.zeros(20, 32)
    for a, b in zip(Q.quantize_nvfp4(z), ref_quantize_nvfp4(z)):
        assert torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                           b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b)


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot", "nvfp4"])
def test_the_callers_fp32_weight_is_not_written(monkeypatch, fmt):
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", 1024 * 16)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 1024 * 16)
    w = weight(100, 1024)
    before = w.clone()
    Q.quantize_weight(w, fmt)
    assert torch.equal(w, before)
    Q.quantize_weight(w[:, :1000], fmt)  # a non-contiguous view of it
    assert torch.equal(w, before)


# ---------------------------------------------------------------- requantizing a quantized weight


@pytest.mark.parametrize("src", ["int8", "int8_convrot", "nvfp4"])
def test_dequantize_rows_are_the_dequantized_rows(src):
    w = weight(300, 2048)
    qw = ref_quantize_weight(w, src)
    full = qw.dequantize(torch.float32)
    for a, b in [(0, 300), (0, 160), (100, 300), (37, 299), (299, 300)]:
        part = qw.dequantize_rows(a, b)
        if src == "int8_convrot" and (b - a) * 2048 // 256 < 1000:
            assert torch.allclose(part, full[a:b], rtol=0, atol=1e-6)  # (the rotation's matmul at a few rows)
        else:
            assert torch.equal(part, full[a:b]), (src, a, b)
    assert torch.equal(qw.dequantize_rows(5, 9, torch.bfloat16), qw.dequantize(torch.bfloat16)[5:9])


@pytest.mark.parametrize("src,dst", [("int8", "nvfp4"), ("int8_convrot", "nvfp4"), ("int8_convrot", "int8"),
                                     ("nvfp4", "int8_convrot"), ("nvfp4", "int8"), ("int8", "int8_convrot")])
def test_requantize_same_bytes_as_dequantize_then_quantize(monkeypatch, src, dst):
    """install_state's format change on load (an int8 file -> nvfp4 on a 16 GB card, say)."""
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", 4096 * 80)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 4096 * 70)
    qw = ref_quantize_weight(weight(333, 4096), src)
    same(Q.requantize(qw, dst), ref_quantize_weight(qw.dequantize(torch.float32), dst))


def test_requantize_rows_and_columns_as_fibo_cuts_them(monkeypatch):
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", 4096 * 70)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 1000)
    nv = ref_quantize_weight(weight(300, 2048), "nvfp4")
    same(Q.requantize(nv, "nvfp4", rows=(100, 237)),
         ref_quantize_weight(nv.dequantize(torch.float32)[100:237].contiguous(), "nvfp4"))
    i8 = ref_quantize_weight(weight(400, 4096), "int8_convrot")
    for n in (4000, 3840):  # 3840 = 15 x 256 keeps the rotation; 4000 does not and becomes plain int8
        got = Q.requantize(i8, i8.fmt, i8.group, cols=n)
        same(got, ref_quantize_weight(i8.dequantize(torch.float32)[:, :n].contiguous(), i8.fmt, i8.group))
    assert Q.requantize(i8, "int8_convrot", cols=4000).fmt == "int8"


@pytest.mark.parametrize("rows", [3 * 96, 3 * 96 + 2, 7])
def test_split_rows_nvfp4_same_as_chunking_the_dequantized_weight(monkeypatch, rows):
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 1024 * 10)
    qw = ref_quantize_weight(weight(rows, 1024), "nvfp4")
    got = qw.split_rows(3)
    want = [ref_quantize_weight(p, "nvfp4") for p in qw.dequantize(torch.float32).chunk(3, 0)]
    assert len(got) == len(want)
    for a, b in zip(got, want):
        same(a, b)


@pytest.mark.parametrize("rows", [96, 97])
def test_h3_swap_halves_nvfp4_same_as_before(monkeypatch, rows):
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 1024 * 5)
    qw = ref_quantize_weight(weight(rows, 1024), "nvfp4")
    a, b = qw.dequantize(torch.float32).chunk(2, 0)
    same(C.swap_halves(qw), ref_quantize_weight(torch.cat([b, a]), "nvfp4"))
