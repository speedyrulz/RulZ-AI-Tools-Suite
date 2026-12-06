"""merge_loras (rulztrainer/lora_merge.py): LoRAs merged into the diffusion model's own weights as it loads, before
quantize-on-load. CPU only, on tiny synthetic models: every adapter kind the trainer saves (LoRA, LoKr, LoHa, DoRA on
each) in every file format (lora.LORA_FORMATS), merged through install_state into a fresh base, gives the forward of
the base with the trained adapter on it; quantized loads are merged before quantization; SDXL's unet. facade (conv
LoCon included) and Anima's plain kohya names land as a sampling LoRA does; Wan 2.2 A14B's expert rows land on their
expert; the refusals, warnings, the stamp, the resume check, the metadata and the records."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import lora_merge as M  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.moss import single_file as sf  # noqa: E402

D = 48
NAMES = ["layers.0.q", "layers.0.ff", "layers.1.out", "head"]
EPS = torch.finfo(torch.float32).eps


class Block(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.ff = nn.Linear(d, 2 * d)
        self.out = nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return x + self.out(torch.tanh(self.ff(self.q(self.norm(x)))))


class Tiny(nn.Module):
    def __init__(self, d=D, n=2):
        super().__init__()
        self.layers = nn.ModuleList(Block(d) for _ in range(n))
        self.head = nn.Linear(d, d)

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return self.head(x)


class FakeArch:
    name = "fake"
    label = "Fake"
    modelspec = "fake-model"
    expert_pair = False

    def lora_metadata(self):
        return {"modelspec.architecture": self.modelspec}

    def check_lora_file(self, path, model=None, cfg=None):
        return None


class PairArch(FakeArch):
    name = "pair"
    label = "Pair"
    expert_pair = True


class Pair(nn.Module):
    def __init__(self, high, low):
        super().__init__()
        self.high, self.low = high, low

    def expert(self, name):
        return self.high if name == "high" else self.low


def base_state(seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    m = Tiny()
    out = {}
    for k, v in m.state_dict().items():
        out[k] = torch.randn(v.shape, generator=g) * 0.3 + (1.0 if k.endswith("norm.weight") else 0.0)
    return out


def copy(state):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in state.items()}


def float_model(state) -> Tiny:
    m = Tiny()
    m.load_state_dict(copy(state))
    return m.eval()


def installed(state, quant="auto", dtype=torch.float32, min_dim=16):
    """The families' loader: a meta-device model filled by install_state."""
    with torch.device("meta"):
        m = Tiny()
    sf.install_state(m, copy(state), quant, dtype, min_dim=min_dim)
    return m.eval()


def cfg_of(*rows):
    return SimpleNamespace(merge_loras=[dict(r) for r in rows])


def row(path, strength=1.0, expert="both"):
    return {"path": str(path), "strength": strength, "expert": expert}


def load(rows, state, arch=None, **kw):
    return M.load_merged(arch or FakeArch(), cfg_of(*rows), lambda: installed(state, **kw))


def randomize(injected, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in injected.values():
            for k, p in m.adapter_params().items():
                if k == "dora_scale":
                    p.mul_(1 + 0.3 * (torch.rand(p.shape, generator=g) - 0.5))
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.25)


def adapter_file(tmp_path, state, kind="lora", dora=False, fmt="comfy", seed=1, names=NAMES, name="a.safetensors",
                 meta=None):
    """(path, model with the trained adapter on the base, its adapter): the adapter saved as the trainer saves it."""
    m = float_model(state)
    inj = L.inject_lora(m, 4, 3.0, [], names=names, kind=kind, factor=4, dora=dora)
    randomize(inj, seed)
    path = tmp_path / name
    L.save_lora(inj, path, metadata=meta or {}, dtype=torch.float32, fmt=fmt)
    return path, m, inj


X = torch.randn(3, 5, D, generator=torch.Generator().manual_seed(7))


# ---------------------------------------------------------------- every kind x every format


KINDS = [("lora", False), ("lora", True), ("lokr", False), ("lokr", True), ("loha", False), ("loha", True)]


@pytest.mark.parametrize("fmt", L.LORA_FORMATS)
@pytest.mark.parametrize("kind,dora", KINDS)
@pytest.mark.parametrize("strength", [1.0, 0.7, -0.6])
def test_merged_model_is_the_base_with_the_adapter(tmp_path, kind, dora, fmt, strength):
    state = base_state()
    try:
        path, ref, inj = adapter_file(tmp_path, state, kind, dora, fmt)
    except ValueError as e:  # kohya holds plain LoRA only
        assert fmt == "kohya"
        pytest.skip(str(e))
    L.set_multiplier(inj, strength)
    merged = load([row(path, strength)], state)
    with torch.no_grad():
        want, got = ref(X), merged(X)
    assert torch.allclose(got, want, atol=2e-4, rtol=2e-4), (got - want).abs().max()
    assert M.stamp(merged)[0]["strength"] == strength
    assert all(isinstance(m, nn.Linear) for n, m in merged.named_modules() if n in NAMES)  # no adapter layers


def test_bf16_load_is_the_rounded_merge(tmp_path):
    state = base_state()
    path, ref, inj = adapter_file(tmp_path, state, "lora")
    bf = {k: v.to(torch.bfloat16) for k, v in state.items()}
    merged = load([row(path, 0.8)], bf, dtype=torch.bfloat16)
    exact = load([row(path, 0.8)], {k: v.float() for k, v in bf.items()})
    w = merged.layers[0].q.weight
    assert w.dtype == torch.bfloat16
    assert torch.allclose(w.float(), exact.layers[0].q.weight.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-3)


def test_matches_the_sampling_lora_path(tmp_path):
    """attach_extra_lora (the sampling-only LoRA) and the merge read a file the same way."""
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state, "lokr", fmt="peft")
    side = float_model(state)
    assert L.attach_extra_lora(side, str(path), 0.9) == len(NAMES)
    L.set_extras_enabled(side, True)
    merged = load([row(path, 0.9)], state)
    with torch.no_grad():
        assert torch.allclose(merged(X), side(X), atol=2e-4, rtol=2e-4)


# ---------------------------------------------------------------- quantized loads


@pytest.mark.parametrize("fmt", ["int8", "nvfp4"])
def test_merged_before_quantize_on_load(tmp_path, fmt):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state, "lora", dora=True)
    flt = load([row(path, 0.9)], state, quant="none")
    q = load([row(path, 0.9)], state, quant=fmt)
    for name in ("layers.0.q", "layers.0.ff", "layers.1.out", "head"):
        mod = q.get_submodule(name)
        assert isinstance(mod, Q.QuantLinear) and mod.fmt == fmt
        want = Q.quantize_weight(flt.get_submodule(name).weight.float(), fmt).dequantize(torch.float32)
        assert torch.allclose(mod.qw.dequantize(torch.float32), want, atol=1e-6), name
        plain = Q.quantize_weight(state[name + ".weight"], fmt).dequantize(torch.float32)
        assert not torch.allclose(mod.qw.dequantize(torch.float32), plain, atol=1e-3)  # (the merge is in it)


@pytest.mark.parametrize("target", ["auto", "nvfp4", "none"])
def test_a_file_quantized_layer_is_merged_and_quantized_once(tmp_path, target):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state, "lora")
    qstate = {k: (Q.quantize_weight(v, "int8") if k.endswith(".weight") and v.dim() == 2 else v)
              for k, v in state.items()}
    deq = {k: (v.dequantize(torch.float32) if isinstance(v, Q.QuantWeight) else v) for k, v in qstate.items()}
    flt = load([row(path, 1.1)], deq, quant="none")
    got = load([row(path, 1.1)], qstate, quant=target)
    mod = got.layers[0].ff
    want_w = flt.layers[0].ff.weight.float()
    if target == "none":
        assert isinstance(mod, nn.Linear) and torch.allclose(mod.weight, want_w, atol=1e-6)
        return
    fmt = "int8" if target == "auto" else target  # "auto" keeps the file's own format
    assert isinstance(mod, Q.QuantLinear) and mod.fmt == fmt
    want = Q.quantize_weight(want_w, fmt).dequantize(torch.float32)
    assert torch.allclose(mod.qw.dequantize(torch.float32), want, atol=1e-6)
    assert torch.allclose(mod.bias.float(), flt.layers[0].ff.bias.float())


def test_a_layer_quantized_before_the_finish_is_dequantized_merged_requantized(tmp_path):
    """A loader that quantizes a layer outside install_state: finish dequantizes, merges, quantizes to its format."""
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state, "lora")
    flt = load([row(path)], state)

    def loader():
        m = float_model(state)
        Q.quantize_module_linears(m, "int8", min_dim=16)
        return m

    got = M.load_merged(FakeArch(), cfg_of(row(path)), loader)
    mod = got.layers[1].out
    assert isinstance(mod, Q.QuantLinear) and mod.fmt == "int8"
    # (the base was rounded to int8 first: the merge lands on its dequantized weight)
    base = Q.quantize_weight(state["layers.1.out.weight"], "int8").dequantize(torch.float32)
    delta = flt.layers[1].out.weight - state["layers.1.out.weight"]
    want = Q.quantize_weight(base + delta, "int8").dequantize(torch.float32)
    assert torch.allclose(mod.qw.dequantize(torch.float32), want, atol=1e-5)


def test_stream_quantizing_loaders_leave_merged_layers_float():
    """MiniMax H3 quantizes while it reads; a layer a merge may change stays float for install_state (defers)."""
    assert not M.defers("layers.0.q.weight")  # no merge open
    ctx = M._Context(FakeArch(), [SimpleNamespace(changes=[SimpleNamespace(name="layers.0.q")])], [], True, "x")
    with M._opened(ctx):
        assert M.defers("layers.0.q.weight")
        assert not M.defers("layers.0.ff.weight")
        assert not M.defers("layers.0.q.bias")


# ---------------------------------------------------------------- diffs, norms, order


def comfy_decompose(w, delta, dora, strength):
    """comfy/weight_adapter/base.py weight_decompose, the input axis (dora [1, in])."""
    calc = w + delta
    norm = calc.transpose(0, 1).reshape(calc.shape[1], -1).norm(dim=1, keepdim=True).reshape(calc.shape[1], 1)
    norm = norm.transpose(0, 1) + EPS
    calc = calc * (dora / norm)
    return w + strength * (calc - w)


def test_diff_diff_b_and_norm_offsets(tmp_path):
    state = base_state()
    g = torch.Generator().manual_seed(3)
    f = {"diffusion_model.layers.0.q.diff": torch.randn(D, D, generator=g),
         "diffusion_model.layers.0.q.diff_b": torch.randn(D, generator=g),
         "diffusion_model.layers.0.norm.diff": torch.randn(D, generator=g),
         "diffusion_model.layers.0.norm.diff_b": torch.randn(D, generator=g),
         "diffusion_model.layers.1.norm.w_norm": torch.randn(D, generator=g),
         "diffusion_model.layers.1.norm.b_norm": torch.randn(D, generator=g)}
    path = tmp_path / "d.safetensors"
    save_file(f, str(path))
    m = load([row(path, 0.5)], state)
    for key, (mod, attr) in {"layers.0.q.diff": ("layers.0.q", "weight"), "layers.0.q.diff_b": ("layers.0.q", "bias"),
                             "layers.0.norm.diff": ("layers.0.norm", "weight"),
                             "layers.0.norm.diff_b": ("layers.0.norm", "bias"),
                             "layers.1.norm.w_norm": ("layers.1.norm", "weight"),
                             "layers.1.norm.b_norm": ("layers.1.norm", "bias")}.items():
        want = state[f"{mod}.{attr}"] + 0.5 * f["diffusion_model." + key]
        assert torch.allclose(getattr(m.get_submodule(mod), attr), want, atol=1e-6), key


def _lora_file(path, name, down, up, alpha, dora=None, meta=None):
    t = {f"diffusion_model.{name}.lora_down.weight": down, f"diffusion_model.{name}.lora_up.weight": up,
         f"diffusion_model.{name}.alpha": torch.tensor(float(alpha))}
    if dora is not None:
        t[f"diffusion_model.{name}.dora_scale"] = dora
    save_file(t, str(path), metadata=meta or {})


def test_files_merge_in_list_order_each_at_its_strength(tmp_path):
    """DoRA normalizes the weight it finds, so the order counts: ComfyUI's order (each file on the running weight)."""
    state = base_state()
    w = state["layers.0.q.weight"]
    g = torch.Generator().manual_seed(5)
    d1, u1 = torch.randn(4, D, generator=g) * 0.3, torch.randn(D, 4, generator=g) * 0.3
    dora = (w + u1 @ d1 * 0.5).norm(dim=0, keepdim=True) * (1 + 0.2 * torch.rand(1, D, generator=g))
    d2, u2 = torch.randn(2, D, generator=g) * 0.3, torch.randn(D, 2, generator=g) * 0.3
    _lora_file(tmp_path / "dora.safetensors", "layers.0.q", d1, u1, 2.0, dora)
    _lora_file(tmp_path / "plain.safetensors", "layers.0.q", d2, u2, 2.0)
    a, b = row(tmp_path / "dora.safetensors", 0.8), row(tmp_path / "plain.safetensors", 1.3)
    one = comfy_decompose(w, u1 @ d1 * 0.5, dora, 0.8) + 1.3 * (u2 @ d2)
    two = comfy_decompose(w + 1.3 * (u2 @ d2), u1 @ d1 * 0.5, dora, 0.8)
    got1 = load([a, b], state).layers[0].q.weight
    got2 = load([b, a], state).layers[0].q.weight
    assert torch.allclose(got1, one, atol=1e-5) and torch.allclose(got2, two, atol=1e-5)
    assert not torch.allclose(got1, got2, atol=1e-3)


def test_dora_axis_rules(tmp_path):
    state = base_state()
    w = state["layers.0.ff.weight"]  # [2D, D]: not square
    g = torch.Generator().manual_seed(9)
    down, up = torch.randn(4, D, generator=g) * 0.3, torch.randn(2 * D, 4, generator=g) * 0.3
    out_scale = w.norm(dim=1, keepdim=True) * 1.1  # [out, 1]: the output axis
    _lora_file(tmp_path / "o.safetensors", "layers.0.ff", down, up, 4.0, out_scale)
    got = load([row(tmp_path / "o.safetensors")], state).layers[0].ff.weight
    calc = w + up @ down
    want = calc * (out_scale / (w.norm(dim=1, keepdim=True) + EPS))
    assert torch.allclose(got, want, atol=1e-5)
    # a 1-D scale on a square layer: refused unless the file says its axis
    sq_d, sq_u = torch.randn(4, D, generator=g), torch.randn(D, 4, generator=g)
    _lora_file(tmp_path / "s.safetensors", "layers.0.q", sq_d, sq_u, 4.0, torch.ones(D))
    errors = [m for lvl, m in M.preflight(cfg_of(row(tmp_path / "s.safetensors")), FakeArch()) if lvl == "error"]
    assert errors and "axis" in errors[0]
    _lora_file(tmp_path / "h.safetensors", "layers.0.q", sq_d, sq_u, 4.0, torch.ones(D),
               meta={"rulztrainer_dora": "input axis: <stem>.dora_scale [1, in], ComfyUI's weight_decompose"})
    assert not [m for lvl, m in M.preflight(cfg_of(row(tmp_path / "h.safetensors")), FakeArch()) if lvl == "error"]
    load([row(tmp_path / "h.safetensors")], state)


# ---------------------------------------------------------------- SDXL's unet. facade, Anima's plain kohya names


class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 8, 3, padding=1)
        self.proj = nn.Conv2d(8, 8, 1)
        self.lin = nn.Linear(8, 16)

    def forward(self, x):
        h = self.proj(torch.tanh(self.conv_in(x)))
        return self.lin(h.permute(0, 2, 3, 1))


class Facade(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = Unet()

    def forward(self, x):
        return self.unet(x)


def _facade(seed=0):
    torch.manual_seed(seed)
    return Facade().eval()


def test_sdxl_facade_kohya_conv_locon_and_quantize_after(tmp_path):
    g = torch.Generator().manual_seed(11)
    f = {"lora_unet_conv_in.lora_down.weight": torch.randn(2, 4, 3, 3, generator=g) * 0.3,
         "lora_unet_conv_in.lora_up.weight": torch.randn(8, 2, 1, 1, generator=g) * 0.3,
         "lora_unet_conv_in.alpha": torch.tensor(1.0),
         "lora_unet_proj.lora_down.weight": torch.randn(2, 8, 1, 1, generator=g) * 0.3,
         "lora_unet_proj.lora_up.weight": torch.randn(8, 2, 1, 1, generator=g) * 0.3,
         "lora_unet_proj.alpha": torch.tensor(2.0),
         "lora_unet_lin.lora_down.weight": torch.randn(2, 8, generator=g) * 0.3,
         "lora_unet_lin.lora_up.weight": torch.randn(16, 2, generator=g) * 0.3,
         "lora_unet_lin.alpha": torch.tensor(2.0)}
    path = tmp_path / "k.safetensors"
    save_file(f, str(path))
    side = _facade()
    assert L.attach_extra_lora(side, str(path), 0.8) == 3  # the sampling path: conv hooks and a Linear extra
    L.set_extras_enabled(side, True)
    merged = M.load_merged(FakeArch(), cfg_of(row(path, 0.8)), _facade)
    x = torch.randn(2, 4, 6, 6, generator=g)
    with torch.no_grad():
        assert torch.allclose(merged(x), side(x), atol=1e-5)

    def sdxl_like():  # sdxl.loading._unet_model: the facade, merge_now, then the quantization
        m = _facade()
        M.merge_now(m)
        Q.quantize_module_linears(m.unet, "int8", min_dim=8)
        return m

    q = M.load_merged(FakeArch(), cfg_of(row(path, 0.8)), sdxl_like)
    assert isinstance(q.unet.lin, Q.QuantLinear)
    want = Q.quantize_weight(merged.unet.lin.weight.float(), "int8").dequantize(torch.float32)
    assert torch.allclose(q.unet.lin.qw.dequantize(torch.float32), want, atol=1e-6)
    assert torch.allclose(q.unet.conv_in.weight, merged.unet.conv_in.weight)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(D, D)


class AnimaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attn()


class AnimaLike(nn.Module):
    kohya_plain_names = True

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([AnimaBlock(), AnimaBlock()])


def test_anima_plain_kohya_names(tmp_path):
    g = torch.Generator().manual_seed(2)
    down, up = torch.randn(2, D, generator=g), torch.randn(D, 2, generator=g)
    save_file({"lora_unet_blocks_1_self_attn_q_proj.lora_down.weight": down,
               "lora_unet_blocks_1_self_attn_q_proj.lora_up.weight": up,
               "lora_unet_blocks_1_self_attn_q_proj.alpha": torch.tensor(1.0)}, str(tmp_path / "a.safetensors"))
    torch.manual_seed(0)
    base = AnimaLike()
    w = base.blocks[1].self_attn.q_proj.weight.detach().clone()

    def loader():
        torch.manual_seed(0)
        return AnimaLike()

    m = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "a.safetensors", 2.0)), loader)
    assert torch.allclose(m.blocks[1].self_attn.q_proj.weight, w + 2.0 * (up @ down) * 0.5, atol=1e-6)


# ---------------------------------------------------------------- Wan 2.2 A14B's experts


def test_expert_rows_land_on_their_expert(tmp_path):
    state = base_state()
    hi, _, _ = adapter_file(tmp_path, state, seed=1, name="hi.safetensors")
    lo, _, _ = adapter_file(tmp_path, state, seed=2, name="lo.safetensors")
    both, _, _ = adapter_file(tmp_path, state, seed=3, name="both.safetensors")

    def pair():  # wan22.loading.get_experts: each expert inside its scope
        with M.expert_scope("high"):
            h = installed(state)
        with M.expert_scope("low"):
            low = installed(state)
        return Pair(h, low)

    rows = [row(hi, 1.0, "high"), row(lo, 0.5, "low"), row(both, 0.7)]
    p = M.load_merged(PairArch(), cfg_of(*rows), pair)
    want_h = load([row(hi, 1.0), row(both, 0.7)], state)
    want_l = load([row(lo, 0.5), row(both, 0.7)], state)
    for n in NAMES:
        assert torch.allclose(p.high.get_submodule(n).weight, want_h.get_submodule(n).weight, atol=1e-6)
        assert torch.allclose(p.low.get_submodule(n).weight, want_l.get_submodule(n).weight, atol=1e-6)
    assert [e["expert"] for e in M.stamp(p)] == ["high", "low", "both"]


def test_an_expert_row_on_a_one_model_family_is_refused(tmp_path):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    problems = M.preflight(cfg_of(row(path, 1.0, "high")), FakeArch())
    assert any(lvl == "error" and "Wan 2.2 A14B" in m for lvl, m in problems)
    with pytest.raises(ValueError, match="expert"):
        load([row(path, 1.0, "high")], state)


# ---------------------------------------------------------------- refusals and warnings


def _errors(cfg, arch=None):
    return [m for lvl, m in M.preflight(cfg, arch or FakeArch()) if lvl == "error"]


def _warnings(cfg, arch=None):
    return [m for lvl, m in M.preflight(cfg, arch or FakeArch()) if lvl == "warning"]


@pytest.mark.parametrize("keys,why", [
    ({"diffusion_model.layers.0.q.a1.weight": (D, 4), "diffusion_model.layers.0.q.a2.weight": (4, D),
      "diffusion_model.layers.0.q.b1.weight": (D, 4), "diffusion_model.layers.0.q.b2.weight": (4, D)}, "GLoRA"),
    ({"diffusion_model.layers.0.q.lokr_w1": (4, 4), "diffusion_model.layers.0.q.lokr_w2_a": (12, 2),
      "diffusion_model.layers.0.q.lokr_w2_b": (2, 12), "diffusion_model.layers.0.q.lokr_t2": (2, 2, 1, 1)}, "Tucker"),
    ({"diffusion_model.layers.0.q.hada_w1_a": (D, 2), "diffusion_model.layers.0.q.hada_w1_b": (2, D),
      "diffusion_model.layers.0.q.hada_w2_a": (D, 2), "diffusion_model.layers.0.q.hada_w2_b": (2, D),
      "diffusion_model.layers.0.q.hada_t1": (2, 2, 1, 1)}, "Tucker"),
    ({"diffusion_model.layers.0.q.oft_blocks": (6, 8, 8)}, "OFT"),
    ({"rz_oft.diffusion_model.layers.0.q.oft_blocks": (6, 8, 8),
      "rz_lora.diffusion_model.layers.0.q.lora_down.weight": (4, D),
      "rz_lora.diffusion_model.layers.0.q.lora_up.weight": (D, 4)}, "OFT \\+ LoRA"),
    ({"transformer.layers.0.q.lora_A.weight": (4, D), "transformer.layers.0.q.lora_B.weight": (D, 4),
      "transformer.layers.0.q.lora_magnitude_vector": (D,)}, "magnitude"),
    ({"diffusion_model.layers.0.q.lora_down.weight": (4, D)}, "half a LoRA"),
    ({"diffusion_model.layers.0.q.lora_down.weight": (4, D), "diffusion_model.layers.0.q.lora_up.weight": (D, 4),
      "diffusion_model.layers.0.q.weird": (3,)}, "does not know"),
    ({"diffusion_model.layers.0.q.dora_scale": (1, D)}, "DoRA scale"),
])
def test_refused_kinds(tmp_path, keys, why):
    path = tmp_path / "r.safetensors"
    save_file({k: torch.randn(*s) for k, s in keys.items()}, str(path))
    errors = _errors(cfg_of(row(path)))
    assert errors and any(__import__("re").search(why, e) for e in errors), errors
    with pytest.raises(ValueError):
        load([row(path)], base_state())


def test_a_file_that_fits_no_layer_stops_the_load(tmp_path):
    state = base_state()
    _lora_file(tmp_path / "far.safetensors", "blocks.7.attn.x", torch.randn(2, D), torch.randn(D, 2), 1.0)
    with pytest.raises(ValueError, match="far.safetensors.*none of its 1 entries"):
        load([row(tmp_path / "far.safetensors")], state)


def test_partial_fit_and_text_encoder_entries_warn(tmp_path):
    state = base_state()
    t = {"diffusion_model.layers.0.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.0.q.lora_up.weight": torch.randn(D, 2),
         "diffusion_model.layers.5.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.5.q.lora_up.weight": torch.randn(D, 2),
         "lora_te1_text_model_encoder_layers_0_q_proj.lora_down.weight": torch.randn(2, D),
         "lora_te1_text_model_encoder_layers_0_q_proj.lora_up.weight": torch.randn(D, 2)}
    path = tmp_path / "p.safetensors"
    save_file(t, str(path))
    assert any("text-encoder" in w for w in _warnings(cfg_of(row(path))))
    m = load([row(path)], state)
    notes = M.notes(m)
    assert any("1 of its 2 entries" in n and "layers.5.q" in n for n in notes)
    assert any("2 text-encoder entries" in n for n in notes)
    want = state["layers.0.q.weight"] + t["diffusion_model.layers.0.q.lora_up.weight"] @ \
        t["diffusion_model.layers.0.q.lora_down.weight"]
    assert torch.allclose(m.layers[0].q.weight, want, atol=1e-5)


def test_only_text_encoder_entries_is_an_error(tmp_path):
    path = tmp_path / "te.safetensors"
    save_file({"lora_te_text_model_encoder_layers_0_q_proj.lora_down.weight": torch.randn(2, D),
               "lora_te_text_model_encoder_layers_0_q_proj.lora_up.weight": torch.randn(D, 2)}, str(path))
    assert any("only text-encoder entries" in e for e in _errors(cfg_of(row(path))))


def test_modelspec_and_file_checks(tmp_path):
    state = base_state()
    known, _, _ = adapter_file(tmp_path, state, name="k.safetensors", meta={"modelspec.architecture": "krea-2"})
    odd, _, _ = adapter_file(tmp_path, state, name="o.safetensors", meta={"modelspec.architecture": "something-else"})
    own, _, _ = adapter_file(tmp_path, state, name="w.safetensors", meta={"modelspec.architecture": "fake-model/lora"})
    assert any("made for" in e and "krea-2" in e for e in _errors(cfg_of(row(known))))
    assert not _errors(cfg_of(row(odd))) and any("something-else" in w for w in _warnings(cfg_of(row(odd))))
    assert not _errors(cfg_of(row(own))) and not _warnings(cfg_of(row(own)))
    assert any("file not found" in e for e in _errors(cfg_of(row(tmp_path / "gone.safetensors"))))
    (tmp_path / "x.ckpt").write_bytes(b"0")
    assert any("not a .safetensors" in e for e in _errors(cfg_of(row(tmp_path / "x.ckpt"))))
    (tmp_path / "bad.safetensors").write_bytes(b"not a file")
    assert any("not a readable" in e for e in _errors(cfg_of(row(tmp_path / "bad.safetensors"))))
    w = _warnings(cfg_of(row(own, 0.0), row(own)))
    assert any("strength 0" in m for m in w) and any("merged twice" in m for m in w)
    # check_files=False (paths on another machine): nothing reads the files
    assert not M.preflight(cfg_of(row(tmp_path / "gone.safetensors")), FakeArch(), check_files=False)
    assert M.preflight(SimpleNamespace(merge_loras=[]), FakeArch()) == []


def test_the_family_check_runs(tmp_path):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)

    class Picky(FakeArch):
        def check_lora_file(self, path, model=None, cfg=None):
            raise ValueError("reaches the LLM adapter")

    assert any("LLM adapter" in e for e in _errors(cfg_of(row(path)), Picky()))


def test_rows_normalize_and_refuse():
    cfg = SimpleNamespace(merge_loras=[{"path": " a.safetensors "}, {"path": ""}, {"path": "b", "strength": "0.5",
                                                                                   "expert": "HIGH"}])
    assert M.rows(cfg) == [{"path": "a.safetensors", "strength": 1.0, "expert": "both"},
                           {"path": "b", "strength": 0.5, "expert": "high"}]
    for bad in (["a"], [{"path": "a", "strength": "x"}], [{"path": "a", "strength": float("nan")}],
                [{"path": "a", "expert": "middle"}], [{"path": "a", "strength": True}]):
        with pytest.raises(ValueError):
            M.rows(SimpleNamespace(merge_loras=bad))
    assert M.rows(SimpleNamespace()) == []
    assert any(lvl == "error" for lvl, _ in M.preflight(SimpleNamespace(merge_loras=[{"path": "a", "expert": "x"}]),
                                                        FakeArch()))


# ---------------------------------------------------------------- the wrapper, the stamp, identity, records


def test_no_family_overrides_the_merging_get_transformer():
    from rulztrainer import archs

    for cls in archs._ARCHS.values():
        for k in cls.__mro__:
            if k is not archs.Arch:
                assert "get_transformer" not in vars(k), f"{k.__name__} overrides Arch.get_transformer"
        assert "_get_transformer" in {n for k in cls.__mro__ for n in vars(k)}


def test_arch_get_transformer_merges_and_stamps(tmp_path):
    from rulztrainer.archs import Arch

    state = base_state()
    path, ref, _ = adapter_file(tmp_path, state)

    class Mine(Arch):
        name = "mine"

        def _get_transformer(self, cfg, model_dir, device=None):
            return installed(state)

    m = Mine().get_transformer(cfg_of(row(path)), None)
    with torch.no_grad():
        assert torch.allclose(m(X), ref(X), atol=2e-4)
    M.require_merged(m, cfg_of(row(path)))
    plain = Mine().get_transformer(SimpleNamespace(merge_loras=[]), None)
    assert M.stamp(plain) is None
    with pytest.raises(RuntimeError, match="without the LoRAs"):
        M.require_merged(plain, cfg_of(row(path)))
    M.require_merged(plain, SimpleNamespace(merge_loras=[]))
    with pytest.raises(RuntimeError):  # stamped with another strength
        M.require_merged(m, cfg_of(row(path, 0.5)))


def test_a_merge_into_another_model_than_the_returned_one_is_refused(tmp_path):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)

    def loader():
        installed(state)  # e.g. a text encoder loaded with install_state inside the transformer's loader
        return float_model(state)

    with pytest.raises(RuntimeError, match="not the diffusion model"):
        M.load_merged(FakeArch(), cfg_of(row(path)), loader)


def test_sample_model_zero_fit_is_a_warning(tmp_path):
    state = base_state()
    _lora_file(tmp_path / "far.safetensors", "blocks.7.attn.x", torch.randn(2, D), torch.randn(D, 2), 1.0)
    arch = FakeArch()
    arch.load_any_transformer = lambda path, device, quant="auto", models_dir="models": installed(state)
    m = M.load_sample(arch, cfg_of(row(tmp_path / "far.safetensors")), "sample.safetensors", "cpu")
    assert any("none of its 1 entries" in n for n in M.notes(m))
    M.require_merged(m, cfg_of(row(tmp_path / "far.safetensors")))


def test_identity_metadata_and_records(tmp_path):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    cfg = cfg_of(row(path, 0.75))
    ident = M.identity(cfg)
    assert ident == [{"name": "a.safetensors", "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "strength": 0.75, "expert": "both"}]
    assert str(tmp_path) not in json.dumps(ident)
    meta = M.metadata(cfg)
    assert M.recorded(meta) == ident
    renamed = [dict(ident[0], name="sent.safetensors")]
    assert M.same(ident, renamed)  # (a file sent to a rented machine is renamed)
    assert not M.same(ident, [dict(ident[0], strength=1.0)])
    assert not M.same(ident, [])
    assert M.metadata(SimpleNamespace(merge_loras=[])) == {}
    assert M.describe(ident) == "a.safetensors x0.75"
    out = tmp_path / "trained.safetensors"
    save_file({"x": torch.zeros(1)}, str(out), metadata=meta)
    assert M.recorded_in(out) == ident


def test_resume_needs_the_same_merge(tmp_path):
    from rulztrainer.trainer import Trainer

    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    cfg = cfg_of(row(path, 0.75))
    tr = Trainer.__new__(Trainer)
    tr._merge_resume_check(cfg, M.identity(cfg), "training state")
    with pytest.raises(ValueError, match="other LoRAs merged"):
        tr._merge_resume_check(cfg, [dict(M.identity(cfg)[0], strength=1.0)], "training state")
    with pytest.raises(ValueError, match="other LoRAs merged"):
        tr._merge_resume_check(cfg, [], "training state")
    with pytest.raises(ValueError, match="other LoRAs merged"):
        tr._merge_resume_check(SimpleNamespace(merge_loras=[]), M.identity(cfg), "training state")
    tr._merge_resume_check(SimpleNamespace(merge_loras=[]), None, "training state")
    # a fine-tune delta's header, read before the model loads
    delta = tmp_path / "ft.safetensors"
    save_file({"layers.0.q.delta": torch.zeros(D, D)}, str(delta), metadata={"rulztrainer_finetune": "deltas"})
    ft_cfg = SimpleNamespace(finetune=True, finetune_resume=str(delta), resume_state="", merge_loras=cfg.merge_loras)
    with pytest.raises(ValueError, match="fine-tune delta"):
        tr._preflight_resume(ft_cfg)
    save_file({"layers.0.q.delta": torch.zeros(D, D)}, str(delta), metadata=M.metadata(cfg))
    tr._preflight_resume(ft_cfg)


def test_saves_record_the_merge_the_model_loaded_with(tmp_path):
    """A merged file replaced while the run trains: the saves (metadata, training state) and the later loads' checks
    use the identity stamped as the model loaded, not the file as it is now."""
    from rulztrainer.trainer import Trainer

    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    cfg = cfg_of(row(path, 0.75))
    before = M.identity(cfg)
    m = load([row(path, 0.75)], state)
    tr = Trainer.__new__(Trainer)
    tr.cfg = cfg
    data = {}
    tr.status = SimpleNamespace(data=data, update=lambda **k: data.update(k))
    tr._merge_loaded(m, "the training model")
    adapter_file(tmp_path, state, seed=9)  # the same name, other weights
    assert not M.same(M.identity(cfg), before)
    assert tr._merged_ident() == before
    assert M.recorded(tr._merge_meta()) == before
    M.require_merged(m, cfg, "a replica", tr._merged_ident())
    with pytest.raises(RuntimeError, match="without the LoRAs"):
        M.require_merged(m, cfg, "a replica")  # (the file as it is now is another merge)
    plain = Trainer.__new__(Trainer)
    plain.cfg = SimpleNamespace(merge_loras=[])
    assert plain._merge_meta() == {} and plain._merged_ident() == []


def test_a_soup_carries_the_merge_its_ingredients_agree_on(tmp_path):
    from rulztrainer import soup

    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    meta = M.metadata(cfg_of(row(path, 0.5)))
    other = M.metadata(cfg_of(row(path, 1.0)))
    files = []
    for i, md in enumerate([meta, meta, other, {}]):
        f = tmp_path / f"ing{i}.safetensors"
        save_file({"x": torch.zeros(1)}, str(f), metadata=md)
        files.append(f)
    assert soup._merged_record(files[:2]) == {M.META_KEY: meta[M.META_KEY]}
    assert soup._merged_record(files[1:3]) == {}  # (different strengths: no one base model)
    assert soup._merged_record([files[0], files[3]]) == {}  # (one ingredient trained without the merge)
    assert soup._merged_record(files[3:]) == {}


def test_a_home_relative_path_resolves_everywhere(tmp_path, monkeypatch):
    state = base_state()
    path, ref, _ = adapter_file(tmp_path, state)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = cfg_of(row("~/a.safetensors"))
    assert not _errors(cfg)
    assert M.identity(cfg)[0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    m = load([row("~/a.safetensors")], state)
    with torch.no_grad():
        assert torch.allclose(m(X), ref(X), atol=2e-4)


def test_model_card_names_the_merged_loras(tmp_path):
    from rulztrainer import modelcard

    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    header = {**M.metadata(cfg_of(row(path, 0.6))), "rulztrainer_dora": "input axis"}
    lines = "\n".join(modelcard._merged_lines(header, {"network_type": "lora", "dora": True}))
    assert "a.safetensors` at strength 0.6" in lines and "DoRA" in lines
    assert modelcard._merged_lines({}, {}) == []
    clean = modelcard.clean_header(header, tmp_path / "job")
    assert json.loads(clean["rulztrainer_merged_loras"])[0]["name"] == "a.safetensors"


def test_lora_tester_reads_the_merge_rows(tmp_path):
    from rulztrainer import loratest

    rows = loratest.merge_rows({"merge_loras": [{"path": "C:\\loras\\a.safetensors", "strength": 0.5},
                                                {"path": ""}, {"path": "/x/b.safetensors", "expert": "high"}]}, "cfg")
    assert [(n, s, e) for _, n, s, e in rows] == [("a.safetensors", 0.5, "both"), ("b.safetensors", 1.0, "high")]
    assert loratest.merge_text([("a.safetensors", 0.5, "both")]) == "a.safetensors x0.5"
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    assert loratest.recorded_merges(path) == []
    tagged = tmp_path / "t.safetensors"
    save_file({"x": torch.zeros(1)}, str(tagged), metadata=M.metadata(cfg_of(row(path, 0.5))))
    assert loratest.recorded_merges(tagged) == [("a.safetensors", 0.5, "both")]
