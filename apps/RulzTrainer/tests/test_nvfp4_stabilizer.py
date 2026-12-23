"""nvfp4_stabilizer_rank: a float weight quantized to nvfp4 keeps its top-r SVD part in bf16 beside the 4-bit residual
(quant._low_rank_rows, QuantWeight.lr_up / lr_down, after FourTune / SVDQuant).

The split must be exact up to the residual's own 4-bit rounding (L_up @ L_down + dequantize(R) is the weight it was
made from), lower the 4-bit error on a weight with outlier columns, and every reader of the weight must see the whole
weight: dequantize / dequantize_rows, requantize (cuts, format changes), split_rows, the forward and backward of every
QuantLinear path, checkpointing's saved tensors, block swap's buffers, the loaders' device moves, LoRA merge and the
fine-tune's copies. Nothing here needs a GPU: the native FP4 matmul is stood in for by its exact eager maths
(quant._nvfp4_mm_eager).
"""
import logging
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulztrainer import quant as Q  # noqa: E402


def _outlier_weight(n=384, k=512, seed=0):
    """A weight whose few outlier input columns and low-rank part the 4-bit blocks round badly."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    w[:, [3, 77, 200, 401 % k]] *= 40
    return w + (torch.randn(n, 4, generator=g) @ torch.randn(4, k, generator=g)) * 0.05


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _rel_max(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


@pytest.fixture
def default_rank():
    """set_nvfp4_stabilizer for one test, back to off afterwards."""
    yield Q.set_nvfp4_stabilizer
    Q.set_nvfp4_stabilizer(0)


# ---------------------------------------------------------------- the split

@pytest.mark.parametrize("rank", [8, 32])
def test_split_is_exact_and_lowers_the_error(rank):
    w = _outlier_weight()
    plain = Q.quantize_weight(w, "nvfp4", stabilizer_rank=0)
    st = Q.quantize_weight(w, "nvfp4", stabilizer_rank=rank)
    assert not plain.stabilized and st.stabilized
    assert st.lr_up.shape == (384, rank) and st.lr_down.shape == (rank, 512)
    assert st.lr_up.dtype == st.lr_down.dtype == torch.bfloat16
    resid = st.dequantize(torch.float32, low_rank=False)
    whole = st.dequantize(torch.float32)
    # the whole weight is the residual plus the factors' product (one fp32 sum)
    assert torch.allclose(whole, resid + st.lr_up.float() @ st.lr_down.float(), rtol=0, atol=1e-6)
    # the residual's 4-bit rounding is the only error left: its codes hold W - L_up L_down to nvfp4's precision
    target = w - st.lr_up.float() @ st.lr_down.float()
    assert _rel(resid, target) < 0.12  # (nvfp4 of a Gaussian-like residual: ~9 %)
    e_plain, e_st = _rel(plain.dequantize(torch.float32), w), _rel(whole, w)
    assert e_st < 0.3 * e_plain, (e_plain, e_st)
    # the low-rank part is close to the exact truncated SVD's (randomized SVD with power iterations; bf16 factors)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    best = (w - (u[:, :rank] * s[:rank]) @ vh[:rank]).norm()
    got = (w - st.lr_up.float() @ st.lr_down.float()).norm()
    assert got <= 1.02 * best, (got / best).item()


def test_split_is_deterministic_and_never_writes_the_source():
    w = _outlier_weight()
    keep = w.clone()
    a = Q.quantize_weight(w, "nvfp4", stabilizer_rank=16)
    b = Q.quantize_weight(w, "nvfp4", stabilizer_rank=16)
    assert torch.equal(w, keep)  # (an fp32 weight's .float() is the tensor itself: the residual is out of place)
    for t in ("qdata", "scale", "scale2", "lr_up", "lr_down"):
        x, y = getattr(a, t), getattr(b, t)
        assert torch.equal(x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x,
                           y.view(torch.uint8) if y.dtype == torch.float8_e4m3fn else y), t


def test_split_in_row_chunks_matches_one_chunk(monkeypatch):
    """The SVD's products and the residual are taken a row chunk at a time: small chunks give the same factors up to
    fp32 summation order (memory stays one fp32 chunk plus thin [rows or cols, rank + oversample] matrices)."""
    w = _outlier_weight(n=300, k=256).bfloat16()
    one = Q.quantize_weight(w, "nvfp4", stabilizer_rank=8)
    monkeypatch.setattr(Q, "QUANT_CHUNK_ELEMENTS", 7 * 256)
    monkeypatch.setattr(Q, "NVFP4_CHUNK_ELEMENTS", 5 * 256)
    assert len(Q._row_chunks(300, 256, Q.QUANT_CHUNK_ELEMENTS)) > 40
    many = Q.quantize_weight(w, "nvfp4", stabilizer_rank=8)
    prod1 = one.lr_up.float() @ one.lr_down.float()
    prod2 = many.lr_up.float() @ many.lr_down.float()
    assert _rel(prod2, prod1) < 2e-2  # (bf16 factors of the same subspace)
    assert _rel(many.dequantize(torch.float32), one.dequantize(torch.float32)) < 2e-2


def test_rank_above_the_weight_and_zero_weight():
    w = torch.randn(40, 48)
    st = Q.quantize_weight(w, "nvfp4", stabilizer_rank=64)  # clamped to min(rows, cols)
    assert st.lr_up.shape == (40, 40) and _rel(st.dequantize(torch.float32), w) < 0.02
    z = Q.quantize_weight(torch.zeros(32, 64), "nvfp4", stabilizer_rank=4)
    assert torch.isfinite(z.dequantize(torch.float32)).all() and z.dequantize(torch.float32).abs().max() == 0


def test_only_nvfp4_keeps_one(default_rank):
    default_rank(16)
    w = _outlier_weight()
    assert not Q.quantize_weight(w, "int8").stabilized
    assert not Q.quantize_weight(w, "int8_convrot").stabilized
    assert Q.quantize_weight(w, "nvfp4").stabilized  # the default applies to quantize_weight
    assert not Q.quantize_weight(w, "nvfp4", stabilizer_rank=0).stabilized
    with pytest.raises(ValueError, match="only nvfp4"):
        Q.QuantWeight("int8", torch.zeros(2, 2, dtype=torch.int8), torch.ones(2, 1), None, (2, 2),
                      lr_up=torch.zeros(2, 1), lr_down=torch.zeros(1, 2))
    with pytest.raises(ValueError, match="0 \\(off\\) or more"):
        Q.set_nvfp4_stabilizer(-1)
    assert Q.stabilizer_bytes(3072, 12288, 32) == 2 * 32 * (3072 + 12288)
    st = Q.quantize_weight(w, "nvfp4")
    assert st.nbytes() == Q.quantize_weight(w, "nvfp4", stabilizer_rank=0).nbytes() + Q.stabilizer_bytes(384, 512, 16)


# ---------------------------------------------------------------- every reader of the weight

def test_dequantize_rows_and_dtype():
    st = Q.quantize_weight(_outlier_weight(), "nvfp4", stabilizer_rank=16)
    full = st.dequantize(torch.float32)
    for a, b in [(0, 1), (5, 133), (300, 384)]:
        assert torch.allclose(st.dequantize_rows(a, b), full[a:b], rtol=0, atol=1e-6)
        assert torch.allclose(st.dequantize_rows(a, b, low_rank=False),
                              st.dequantize(torch.float32, low_rank=False)[a:b], rtol=0, atol=0)
    assert torch.equal(st.dequantize(torch.bfloat16), full.bfloat16())  # summed in fp32, rounded once


def test_requantize_cuts_and_split_rows_keep_the_stabilizer():
    w = _outlier_weight()
    st = Q.quantize_weight(w, "nvfp4", stabilizer_rank=16)
    full = st.dequantize(torch.float32)
    cut = Q.requantize(st, "nvfp4", rows=(32, 300), cols=448)
    assert cut.stabilized and torch.equal(cut.lr_up, st.lr_up[32:300]) and torch.equal(cut.lr_down,
                                                                                      st.lr_down[:, :448])
    assert cut.orig_shape == (268, 448)
    # the residual is requantized (a second rounding, of the small residual only): far below the plain 4-bit error
    plain_err = _rel(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0).dequantize(torch.float32), w)
    assert _rel(cut.dequantize(torch.float32), full[32:300, :448]) < 0.3 * plain_err
    parts = st.split_rows(3)
    assert len(parts) == 3 and all(p.stabilized for p in parts)
    joined = torch.cat([p.dequantize(torch.float32) for p in parts])
    assert joined.shape == full.shape and _rel(joined, full) < 0.3 * plain_err
    assert torch.equal(torch.cat([p.lr_up for p in parts]), st.lr_up)


def test_requantize_to_int8_takes_the_whole_weight_and_int8_to_nvfp4_gets_one(default_rank):
    w = _outlier_weight()
    st = Q.quantize_weight(w, "nvfp4", stabilizer_rank=16)
    i8 = Q.requantize(st, "int8")
    direct = Q.quantize_weight(st.dequantize(torch.float32), "int8")  # requantize's definition: the same bytes
    assert not i8.stabilized and torch.equal(i8.qdata, direct.qdata) and torch.equal(i8.scale, direct.scale)
    file_int8 = Q.quantize_weight(w, "int8")
    default_rank(0)
    assert not Q.requantize(file_int8, "nvfp4").stabilized
    default_rank(16)
    again = Q.requantize(file_int8, "nvfp4")  # (the int8 values are within half a step of the float weight)
    plain_err = _rel(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0).dequantize(torch.float32), w)
    assert again.stabilized and _rel(again.dequantize(torch.float32), w) < 0.3 * plain_err
    plain_nvfp4 = Q.quantize_weight(w, "nvfp4", stabilizer_rank=0)
    assert not Q.requantize(plain_nvfp4, "nvfp4", rows=(0, 100)).stabilized  # an nvfp4 weight never gets a new one


def test_nvfp4_file_notes_once_and_keeps_none(default_rank, caplog):
    qw = Q.quantize_weight(_outlier_weight(), "nvfp4", stabilizer_rank=0)
    default_rank(8)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        a = Q.quant_weight_from_comfy({"format": "nvfp4", "orig_shape": [384, 512]}, qw.qdata, qw.scale, qw.scale2)
        b = Q.quant_weight_from_comfy({"format": "nvfp4", "orig_shape": [384, 512]}, qw.qdata, qw.scale, qw.scale2)
    assert not a.stabilized and not b.stabilized
    assert sum("no bf16 weight to split" in r.message for r in caplog.records) == 1


def test_to_moves_every_tensor_and_the_loaders_copy_keeps_it():
    from rulztrainer.moss import single_file as sf

    st = Q.quantize_weight(_outlier_weight(), "nvfp4", stabilizer_rank=8)
    for moved in (st.to("cpu"), sf._qw_to(st, "cpu")):
        assert moved.stabilized and torch.equal(moved.lr_up, st.lr_up) and torch.equal(moved.lr_down, st.lr_down)
        assert torch.equal(moved.dequantize(torch.float32), st.dequantize(torch.float32))


def test_h3_swap_halves_keeps_the_stabilizer():
    from rulztrainer.h3 import convert as C

    w = _outlier_weight(n=200)
    st = Q.quantize_weight(w, "nvfp4", stabilizer_rank=8)
    sw = C.swap_halves(st)
    full = st.dequantize(torch.float32)
    want = torch.cat([full[100:], full[:100]])
    plain_err = _rel(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0).dequantize(torch.float32), w)
    assert sw.stabilized and _rel(sw.dequantize(torch.float32), want) < 0.3 * plain_err


# ---------------------------------------------------------------- QuantLinear

def _layer(rank=16, bias=True, n=384, k=512, seed=0, dtype=torch.bfloat16):
    w = _outlier_weight(n, k, seed)
    b = torch.randn(n, generator=torch.Generator().manual_seed(seed + 1)) * 0.1 if bias else None
    return Q.QuantLinear(Q.quantize_weight(w, "nvfp4", stabilizer_rank=rank), b, dtype), w, b


def _fwd_bwd(layer, x, g):
    x = x.detach().clone().requires_grad_(True)
    y = layer(x)
    y.backward(g)
    return y.detach(), x.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dequantize_path_matches_a_dense_reference(dtype):
    """The CPU (dequantize) path: forward and grad_x against linear() with the whole dequantized weight."""
    layer, w, b = _layer(dtype=dtype)
    assert layer.lr_up is not None and "stabilizer rank 16" in repr(layer)
    x = torch.randn(3, 29, 512, generator=torch.Generator().manual_seed(2)).to(dtype)
    g = torch.randn(3, 29, 384, generator=torch.Generator().manual_seed(3)).to(dtype)
    y, gx = _fwd_bwd(layer, x, g)
    wd = layer.dequantized(torch.float32)
    y_ref = nn.functional.linear(x.float(), wd, b)
    gx_ref = g.float() @ wd
    tol = 1e-5 if dtype == torch.float32 else 2.0 ** -6
    assert _rel_max(y.float(), y_ref) < tol and _rel_max(gx.float(), gx_ref) < tol
    # ... and close to the float weight it was made from, far closer than plain nvfp4
    plain = Q.QuantLinear(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0), b, dtype)
    y_w = nn.functional.linear(x.float(), w, b)
    assert _rel(y.float(), y_w) < 0.3 * _rel(_fwd_bwd(plain, x, g)[0].float(), y_w)


@pytest.fixture
def cpu_native(monkeypatch):
    """The native FP4 path on the CPU: nvfp4_native_supported without its CUDA / Blackwell check, and the FP4 tensor
    cores' product as its exact eager maths."""
    def supported(x, qw):
        k = x.shape[-1]
        return qw.fmt == "nvfp4" and k % 32 == 0 and qw.qdata.shape[1] * 2 == k

    monkeypatch.setattr(Q, "nvfp4_native_supported", supported)
    monkeypatch.setattr(Q, "_nvfp4_scaled_mm", Q._nvfp4_mm_eager)
    monkeypatch.setattr(Q, "_NVFP4_WARNED", False)


@pytest.mark.parametrize("bias", [True, False])
def test_native_path_adds_the_low_rank_part(cpu_native, bias):
    layer, w, b = _layer(bias=bias)
    x = torch.randn(2, 33, 512, generator=torch.Generator().manual_seed(4)).bfloat16()
    g = torch.randn(2, 33, 384, generator=torch.Generator().manual_seed(5)).bfloat16()
    assert layer.uses_native_fp4(x)
    y, gx = _fwd_bwd(layer, x, g)
    assert not Q._NVFP4_WARNED
    wd = layer.dequantized(torch.float32)
    # forward: W4A4 on the residual (the activations' 4-bit error) + the bf16 low-rank part
    y_ref = nn.functional.linear(x.float(), wd, b)
    assert _rel(y.float(), y_ref) < 0.08
    plain = Q.QuantLinear(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0), b)
    y_w = nn.functional.linear(x.float(), w, b)
    assert _rel(y.float(), y_w) < 0.6 * _rel(_fwd_bwd(plain, x, g)[0].float(), y_w)
    # the exact bf16 backward: the whole weight
    assert _rel_max(gx.float(), g.float() @ wd) < 2.0 ** -6
    # nvfp4_forward without the stabilizer's part would miss it by far more than the 4-bit error
    resid_only = nn.functional.linear(x.float(), layer.qw.dequantize(torch.float32, low_rank=False), b)
    assert _rel(resid_only, y_ref) > 0.3


def test_saved_tensors_survive_checkpointing(cpu_native):
    from torch.utils.checkpoint import checkpoint

    layer, _, _ = _layer()
    x = torch.randn(17, 512, generator=torch.Generator().manual_seed(6)).bfloat16()
    g = torch.randn(17, 384, generator=torch.Generator().manual_seed(7)).bfloat16()
    plain_y, plain_gx = _fwd_bwd(layer, x, g)
    xc = x.clone().requires_grad_(True)
    yc = checkpoint(layer, xc, use_reentrant=False)
    yc.backward(g)
    assert torch.equal(yc.detach(), plain_y) and torch.equal(xc.grad, plain_gx)


def test_buffers_move_with_the_module_and_set_weight():
    from rulztrainer import blockswap

    layer, w, _ = _layer(rank=8)
    names = {n for n, _ in layer.named_buffers()}
    assert {"lr_up", "lr_down"} <= names and {"lr_up", "lr_down"} <= set(layer.state_dict())
    block = nn.Sequential(layer)
    moved = {name for _, name, is_buf, _ in blockswap._frozen_tensors(block) if is_buf}
    assert {"lr_up", "lr_down"} <= moved  # block swap streams them with the codes
    plain, _, _ = _layer(rank=0)
    assert plain.lr_up is None and "lr_up" not in plain.state_dict()
    new = Q.quantize_weight(w * 0.5, "nvfp4", stabilizer_rank=4)
    layer.set_weight(new)
    assert layer.lr_up.shape == (384, 4)
    assert torch.equal(layer.dequantized(torch.float32), new.dequantize(torch.float32))
    layer.set_weight(Q.quantize_weight(w, "nvfp4", stabilizer_rank=0))
    assert layer.lr_up is None and layer.qw.lr_down is None
    with pytest.raises(ValueError, match="set_weight"):
        layer.set_weight(Q.quantize_weight(w[:10], "nvfp4"))


def test_lora_merge_requantizes_with_the_stabilizer(default_rank):
    """lora_merge.apply_pending's re-quantization of a merged layer (set_weight): the new stabilizer replaces the
    old with the codes; the layer's weight is the merged one."""
    layer, w, _ = _layer(rank=8)
    default_rank(8)
    merged = layer.dequantized(torch.float32) + 0.01
    layer.set_weight(Q.quantize_weight(merged, layer.fmt, layer.group))
    assert layer.lr_up is not None
    assert _rel(layer.dequantized(torch.float32), merged) < 0.05


def test_finetune_copies_keep_the_stabilizer():
    from rulztrainer import finetune as FT

    layer, _, _ = _layer(rank=8, n=256, k=256)
    model = nn.Sequential(layer)
    ft = FT.FineTuner(model, ["0"], "cpu")
    slot = ft.slots["0"]
    assert slot.base.stabilized
    assert torch.equal(ft.base_weight(slot), layer.dequantized(torch.float32))
    assert ft._to_device(slot).stabilized


def test_recipe_hash_counts_the_stabilizer_rank_only_when_set():
    from rulztrainer import remoterender

    base = {"model_arch": "krea2", "transformer_quant": "nvfp4"}
    assert remoterender.recipe_hash(base, {}) == remoterender.recipe_hash({**base, "nvfp4_stabilizer_rank": 0}, {})
    assert remoterender.recipe_hash(base, {}) != remoterender.recipe_hash({**base, "nvfp4_stabilizer_rank": 32}, {})
