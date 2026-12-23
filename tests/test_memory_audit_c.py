"""Memory held longer or wider than needed: sampling-only and merged LoRAs kept in their file's precision, the int8
backward's scaled gradient, the float Linears of a model quantized in place, the intruders tool's unused base SVD
factors and Hull's per-shape stacks. Each has a check of what is alive and one that the numbers are what they were.
CPU only."""
import copy
import gc
import sys
import weakref
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import intruders as I  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import lora_merge as M  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.optimizers import hull as H  # noqa: E402

HALVES = [torch.bfloat16, torch.float16]


def size(*tensors) -> int:
    """The bytes of the tensors' storages, a shared one counted once."""
    return sum({t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in tensors}.values())


# ---------------------------------------------------------------- LoRA files kept while a run or a load goes on


class Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(16, 8) for _ in "qkv")


class Net(nn.Module):
    """A Linear for a LoRA, one for a full LoKr, one for a decomposed LoKr, a fused qkv's three and a Conv2d."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(16, 24), nn.Linear(24, 16), nn.Linear(16, 16)
        self.blk = nn.ModuleDict({"proj": Proj()})
        self.conv = nn.Conv2d(3, 6, 3, padding=1)

    def forward(self, x):
        y, proj = self.c(self.b(self.a(x))), self.blk["proj"]
        return torch.cat([proj.q(y), proj.k(y), proj.v(y)], -1)


def lora_file(path, dtype):
    g = torch.Generator().manual_seed(1)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.3).to(dtype)

    m = "diffusion_model."
    save_file({f"{m}a.lora_down.weight": rnd(4, 16), f"{m}a.lora_up.weight": rnd(24, 4),
               f"{m}a.alpha": torch.tensor(3.0),
               f"{m}blk.proj.qkv.lora_A.weight": rnd(4, 16), f"{m}blk.proj.qkv.lora_B.weight": rnd(24, 4),
               f"{m}b.lokr_w1": rnd(4, 4), f"{m}b.lokr_w2": rnd(4, 6),
               f"{m}c.lokr_w1": rnd(4, 4), f"{m}c.lokr_w2_a": rnd(4, 2), f"{m}c.lokr_w2_b": rnd(2, 4),
               f"{m}c.alpha": torch.tensor(1.0),
               f"{m}conv.lora_down.weight": rnd(4, 3, 3, 3), f"{m}conv.lora_up.weight": rnd(6, 4, 1, 1)}, str(path))
    return path


def plain_file(path, dtype):
    """lora_file's LoRA entries on Linears alone: what a training adapter reads."""
    state = load_file(str(lora_file(path, dtype)))
    out = path.with_name("plain.safetensors")
    save_file({k: v for k, v in state.items() if "lokr" not in k and "conv" not in k and ".c." not in k}, str(out))
    return out


def entries_of(model):
    """{layer: (first, second)} of the sampling-only entries a model holds."""
    out = {n: m.extras[0][1:3] for n, m in model.named_modules() if isinstance(m, L.LoRALinear)}
    return {**out, "conv": model._rz_conv_extras[0][1:3]}


@pytest.fixture
def fp32_entries(monkeypatch):
    """parse_comfy_lora handing out fp32 whatever the caller asks for, while switched on."""
    real, on = L.parse_comfy_lora, []

    def parse(state, *args, **kw):
        if on:
            kw.pop("keep_half", None)
        return real(state, *args, **kw)

    monkeypatch.setattr(L, "parse_comfy_lora", parse)
    return on


@pytest.mark.parametrize("file_dtype", HALVES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_sampling_lora_is_held_in_its_files_precision(tmp_path, fp32_entries, file_dtype, dtype):
    path = lora_file(tmp_path / "turbo.safetensors", file_dtype)
    torch.manual_seed(0)
    new = Net().to(dtype)
    old = copy.deepcopy(new)
    assert L.attach_extra_lora(new, str(path), 0.7) == 7
    fp32_entries.append(True)
    assert L.attach_extra_lora(old, str(path), 0.7) == 7
    held, was = entries_of(new), entries_of(old)
    assert set(held) == {"a", "b", "c", "blk.proj.q", "blk.proj.k", "blk.proj.v", "conv"}
    for name, factors in held.items():
        built = [name == "c" and i == 1 for i in range(2)]  # the rebuilt LoKr factor is a product: fp32
        for t, t32, is_built in zip(factors, was[name], built):
            assert t.dtype == (torch.float32 if is_built else file_dtype) and t32.dtype == torch.float32, name
            assert torch.equal(t.float(), t32), name
    whole = [[t for n, f in e.items() if n != "c" for t in f] for e in (held, was)]
    assert size(*whole[0]) * 2 == size(*whole[1])

    x, img = torch.randn(5, 16, dtype=dtype), torch.randn(2, 3, 8, 8, dtype=dtype)
    with torch.no_grad():
        plain = new(x)
        for on in (True, False, True):  # a render round, training again, the next round
            L.set_extras_enabled(new, on)
            L.set_extras_enabled(old, on)
            assert torch.equal(new(x), old(x)) and torch.equal(new.conv(img), old.conv(img))
            assert torch.equal(new(x), plain) is not on
        for m in [*new.modules(), *old.modules()]:  # without the staged copies: the entries cast in every forward
            if isinstance(m, L.LoRALinear):
                m.unstage_extras()
        assert torch.equal(new(x), old(x)) and not torch.equal(new(x), plain)


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="reads /proc")
def test_a_sampling_lora_does_not_keep_its_file_mapped(tmp_path):
    path = lora_file(tmp_path / "turbo.safetensors", torch.bfloat16)
    model = Net()
    L.attach_extra_lora(model, str(path))
    gc.collect()
    assert str(path) not in Path("/proc/self/maps").read_text()


@pytest.mark.parametrize("file_dtype", HALVES)
def test_only_a_caller_that_asks_gets_half_precision_factors(tmp_path, file_dtype):
    """A training adapter scales its up factor before casting it, so it needs the fp32 one."""
    state = load_file(str(lora_file(tmp_path / "a.safetensors", file_dtype)))
    for _, first, second, _ in L.parse_comfy_lora(state).values():
        assert first.dtype == second.dtype == torch.float32
    torch.manual_seed(0)
    model = Net().to(torch.bfloat16)
    path = plain_file(tmp_path / "b.safetensors", file_dtype)
    L.attach_training_adapter(model, str(path), 0.7)
    up = load_file(str(path))["diffusion_model.a.lora_up.weight"]
    assert torch.equal(model.a.train_up, (up.float() * (3.0 / 4 * 0.7)).to(torch.bfloat16))


@pytest.mark.parametrize("file_dtype", HALVES)
def test_a_merged_lora_waits_in_its_files_precision(tmp_path, fp32_entries, file_dtype):
    row = {"path": str(lora_file(tmp_path / "m.safetensors", file_dtype)), "strength": 0.8, "expert": "both"}
    new = M._read_file(0, row, None)
    fp32_entries.append(True)
    old = M._read_file(0, row, None)
    shapes = {n: tuple(m.weight.shape) for n, m in Net().named_modules() if getattr(m, "weight", None) is not None}
    assert len(new.changes) == len(old.changes) == 7
    for ch, ch32 in zip(new.changes, old.changes):
        assert ch.name == ch32.name and ch.entry[3] == ch32.entry[3]
        assert ch.entry[1].dtype == file_dtype and ch32.entry[1].dtype == torch.float32
        assert ch.entry[2].dtype == (torch.float32 if ch.name == "c" else file_dtype)
        got, want = M._delta(ch.entry, shapes[ch.name]), M._delta(ch32.entry, shapes[ch.name])
        assert got.dtype == torch.float32 and torch.equal(got, want)
        w = torch.randn(shapes[ch.name], generator=torch.Generator().manual_seed(2))
        assert torch.equal(M._apply_weight(w.clone(), ch), M._apply_weight(w.clone(), ch32))


# ---------------------------------------------------------------- the int8 backward


def old_backward(grad2d, qw, lora):
    """w8a8_backward_x's int8 mode on the CPU, the scaled gradient kept to the end."""
    gh = dn = None
    if lora is not None:
        gh, dn = lora
        if qw.fmt == "int8_convrot":
            dn = Q.rotate_act(dn.float(), qw.group).to(grad2d.dtype)
    g = grad2d * qw.scale.t().to(grad2d.dtype)
    g_i8, g_scale = Q.quantize_act_int8(g)
    w_nk = qw.qdata.t().contiguous().t()
    gx = Q._rescale(Q._int_mm_padded(g_i8, w_nk), g_scale, None, grad2d.dtype)
    if dn is not None:
        gx.addmm_(gh, dn)
    return Q.rotate_act(gx, qw.group) if qw.fmt == "int8_convrot" else gx


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
@pytest.mark.parametrize("fused", [False, True])
def test_the_int8_backward_drops_the_scaled_gradient_before_the_product(monkeypatch, fmt, fused):
    gen = torch.Generator().manual_seed(0)
    qw = Q.quantize_weight(torch.randn(48, 256, generator=gen), fmt)
    grad = torch.randn(32, 48, generator=gen).to(torch.bfloat16)
    lora = None
    if fused:
        lora = (torch.randn(32, 4, generator=gen).to(torch.bfloat16),
                torch.randn(4, 256, generator=gen).to(torch.bfloat16))
    want = old_backward(grad, qw, lora)

    scaled, alive = [], []
    quantize, product = Q.quantize_act_int8, Q._int_mm_padded

    def spy_quantize(x):
        scaled.append(weakref.ref(x))
        return quantize(x)

    def spy_product(a, b):
        alive.append(scaled[0]() is not None)
        return product(a, b)

    monkeypatch.setattr(Q, "quantize_act_int8", spy_quantize)
    monkeypatch.setattr(Q, "_int_mm_padded", spy_product)
    got = Q.w8a8_backward_x(grad, qw, "int8", lora=lora)
    assert alive == [False]
    assert got.dtype == want.dtype and torch.equal(got, want)


# ---------------------------------------------------------------- quantizing a model in place


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64, bias=False))
                                    for _ in range(4))
        self.small, self.skipped = nn.Linear(8, 8), nn.Linear(64, 64)


def old_quantize(model, fmt, min_dim, name_filter):
    done = []
    for name, module in list(model.named_modules()):
        if (not isinstance(module, nn.Linear) or not name_filter(name)
                or not Q.can_quantize(module.weight, fmt, min_dim)):
            continue
        qw = Q.quantize_weight(module.weight.data, fmt)
        ql = Q.QuantLinear(qw, module.bias.data if module.bias is not None else None, module.weight.dtype)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, ql)
        done.append(name)
    return done


@pytest.mark.parametrize("fmt", ["int8", "int8_convrot"])
def test_quantizing_in_place_frees_each_float_layer(monkeypatch, fmt):
    torch.manual_seed(0)
    model = Stack().to(torch.bfloat16)
    other = copy.deepcopy(model)

    def wanted(name):
        return name != "skipped"

    names = old_quantize(other, fmt, 32, wanted)
    refs = [weakref.ref(model.get_submodule(n).weight) for n in names]
    alive, quantize = [], Q.quantize_weight

    def spy(w, f):
        alive.append(sum(r() is not None for r in refs))
        return quantize(w, f)

    monkeypatch.setattr(Q, "quantize_weight", spy)
    assert Q.quantize_module_linears(model, fmt, min_dim=32, name_filter=wanted) == len(names) == 8
    assert alive == [8, 7, 6, 5, 4, 3, 2, 1]  # each gone before the next is quantized
    assert all(r() is None for r in refs)
    assert [type(m) for m in model.modules()] == [type(m) for m in other.modules()]
    assert type(model.small) is type(model.skipped) is nn.Linear
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    for a, b in zip(model.blocks, other.blocks):
        for i in (0, 2):
            assert torch.equal(a[i].qdata, b[i].qdata) and torch.equal(a[i].scale, b[i].scale)
        assert torch.equal(a(x), b(x))


# ---------------------------------------------------------------- the intruders tool


def test_the_intruder_svd_drops_the_base_factors_it_does_not_use(monkeypatch):
    gen = torch.Generator().manual_seed(0)
    W = torch.randn(24, 96, generator=gen)
    merged = W + 3.0 * torch.randn(24, 2, generator=gen) @ torch.randn(2, 96, generator=gen)
    svd = torch.linalg.svd
    U_base, _S_base, _V_base = svd(W, full_matrices=False)
    U, S, V = svd(merged, full_matrices=False)
    want = torch.where((U[:, :8].T @ U_base).abs().max(dim=1).values < 0.8)[0].tolist()

    unused, alive = [], []

    def spy(x, **kw):
        alive.append([r() is not None for r in unused])
        out = svd(x, **kw)
        if not unused:
            unused.extend(weakref.ref(t) for t in out[1:])
        return out

    monkeypatch.setattr(torch.linalg, "svd", spy)
    idx, U2, S2, V2 = I._calc_intruder_ids(W, merged, 8, 0.8)
    assert alive == [[], [False, False]]
    assert idx == want and idx
    assert torch.equal(U2, U) and torch.equal(S2, S) and torch.equal(V2, V)


# ---------------------------------------------------------------- Hull's step


class Live(TorchDispatchMode):
    """The bytes of the storages made while it is on that are still alive, and their peak."""

    def __init__(self):
        super().__init__()
        self.now = self.peak = 0
        self.seen: set = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                storage = t.untyped_storage()
                key, n = storage._cdata, storage.nbytes()
                if key not in self.seen:
                    self.seen.add(key)
                    self.now += n
                    self.peak = max(self.peak, self.now)
                    weakref.finalize(storage, self._gone, key, n)
        return out

    def _gone(self, key, n):
        self.seen.discard(key)
        self.now -= n


class OldHull(H.Hull):
    """The step with every shape's factors, gradients and Grams stacked before the first update."""

    @torch.no_grad()
    def step(self, closure=None):
        layout: dict = {}
        for idx, (a, b) in enumerate(self.pairs):
            if a.grad is None or b.grad is None:
                continue
            if "m" not in self.state[b]:
                self._init_pair(a, b)
            layout.setdefault((b.device, b.shape[1]), {}).setdefault((b.shape[0], a.shape[1]), []).append(idx)
        if not layout:
            return
        counter = self._next_dither()
        rho = self.param_groups[0]["lr"]
        for (device, r), shapes in layout.items():
            gen = self._generator(device, counter) if self.state_dtype == "bf16" else None
            buckets = [self._stack(tuple(indices)) for indices in shapes.values()]
            eye = torch.eye(r, dtype=torch.float64, device=device)
            m0 = torch.cat([bk["m0"] for bk in buckets])
            n0 = torch.cat([bk["n0"] for bk in buckets])
            m = m0 + self.damping * (H._trace(m0) / r)[:, None, None] * eye
            n = n0 + self.damping * (H._trace(n0) / r)[:, None, None] * eye
            t, ti, good = H.balance_frame(m, n, self.ns_iters)
            n_inv = torch.linalg.inv_ex(n, check_errors=False)[0]
            at = 0
            for bk in buckets:
                count = bk["a"].shape[0]
                self._update(bk, t[at:at + count], ti[at:at + count], good[at:at + count], n_inv[at:at + count], rho,
                             gen)
                at += count
            if counter % H.REBALANCE_EVERY == 0:
                for bk in buckets:
                    if r <= min(bk["b"].shape[1], bk["a"].shape[2]):
                        self._rebalance(bk["indices"])

    def _stack(self, indices, region=True):
        pairs = [self.pairs[i] for i in indices]
        a = torch.stack([p for p, _ in pairs])
        b = torch.stack([p for _, p in pairs])
        ad, bd = a.to(torch.float64), b.to(torch.float64)
        out = dict(indices=indices, a=a, b=b, ga=torch.stack([p.grad for p, _ in pairs]),
                   gb=torch.stack([p.grad for _, p in pairs]), m0=bd.mT @ bd, n0=ad @ ad.mT, region=None)
        found = [self._excess.get(id(p)) for _, p in pairs] if region else []
        if any(x is not None for x in found):
            def part(i, like):
                return torch.stack([x[i].to(like.dtype) if x is not None and x[i] is not None
                                    else torch.zeros_like(like) for x in found])

            armed = torch.tensor([x is not None for x in found], device=b.device)
            out["region"] = (part(0, a[0]), part(1, b[0]), part(2, a[0]), part(3, b[0]), armed)
        return out


class Shadow:
    """What bind_ema and a rebalance read of a LoraEMA."""

    def __init__(self, params):
        self.params, self.shadow = params, [p.detach().clone() * 0.9 for p in params]


def hull_run(cls, shapes, steps, state_dtype="fp32", regions=False, ema=False, peak_at=None):
    """(the factors, state and average after `steps`, the peak of new storage in step `peak_at`) on (out, in, rank)
    layers; the first layer starts at B = 0, and one gradient is missing and one not finite along the way."""
    g = torch.Generator().manual_seed(3)

    def rnd(*shape):
        return torch.randn(*shape, generator=g) * 1e-2

    pairs = [(nn.Parameter(rnd(r, i)), nn.Parameter(rnd(o, r))) for o, i, r in shapes]
    pairs[0][1].data.zero_()
    params = [p for pair in pairs for p in pair]
    opt = cls(params, pairs, [1.0 + j for j in range(len(pairs))], [1.0] * len(pairs), lr=1e-3,
              state_dtype=state_dtype, seed=5)
    shadow = Shadow(params) if ema else None
    if ema:
        opt.bind_ema(shadow)
    peak = 0
    for step in range(1, steps + 1):
        opt.zero_grad()
        for j, (a, b) in enumerate(pairs):
            if step == 2 and j == 1:
                continue
            a.grad, b.grad = rnd(*a.shape), rnd(*b.shape)
            if step == 3 and j == 2:
                b.grad[0, 0] = float("nan")
            if regions and j % 2 == 0:
                opt.add_excess(a, b, rnd(*a.shape), rnd(*b.shape), rnd(*a.shape), rnd(*b.shape) if j else None)
        if step == peak_at:
            with Live() as live:
                opt.step()
            peak = live.peak
        else:
            opt.step()
    state = [v for p in params for v in opt.state[p].values()]
    return params + state + (shadow.shadow if ema else []), peak


def same(new, old):
    assert len(new) == len(old)
    for x, y in zip(new, old):
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and torch.equal(x, y) and torch.isfinite(x).all()
        else:  # the dither's counter
            assert x == y


def test_hull_stacks_one_shape_at_a_time():
    shapes = [(64, 64, 8)] * 6 + [(256, 64, 8)] * 4 + [(64, 256, 8)] * 4 + [(64, 320, 8)] * 4
    lora = sum((o + i) * r * 4 for o, i, r in shapes)
    (new, peak), (old, was) = (hull_run(cls, shapes, 2, peak_at=2) for cls in (H.Hull, OldHull))
    assert peak < was - 0.9 * lora, (peak / lora, was / lora)
    same(new, old)


@pytest.mark.parametrize("state_dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("regions", [False, True])
def test_hulls_numbers_are_unchanged(monkeypatch, state_dtype, regions):
    """Several shapes and two ranks, one rank above its layer's width (never rebalanced), the region gains, the bf16
    momenta's dither, a rebalance that moves the weight average, a layer without a gradient and one whose gradient is
    not finite."""
    monkeypatch.setattr(H, "REBALANCE_EVERY", 3)
    shapes = [(24, 32, 4), (24, 32, 4), (48, 32, 4), (24, 32, 4), (2, 32, 4), (32, 48, 8), (40, 48, 8), (48, 32, 4)]
    new, old = (hull_run(cls, shapes, 7, state_dtype, regions, ema=True)[0] for cls in (H.Hull, OldHull))
    same(new, old)
