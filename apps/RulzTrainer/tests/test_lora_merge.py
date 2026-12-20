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
    ({"rz2_lora.diffusion_model.layers.0.q.lora_down.weight": (4, D),  # a layout-2 combined file (a LoKr kind)
      "rz2_lora.diffusion_model.layers.0.q.lora_up.weight": (D, 4),
      "rz2_lokr.diffusion_model.layers.0.q.lokr_w1": (4, 4),
      "rz2_lokr.diffusion_model.layers.0.q.lokr_w2": (12, 12)}, "LoRA \\+ LoKr"),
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


class H3ImageArch(FakeArch):
    label = "MiniMax-H3-Image"
    modelspec = "minimax-h3-image"


class H3Arch(FakeArch):
    label = "MiniMax H3"
    modelspec = "minimax-h3"


def test_a_family_spelled_another_way_matches(tmp_path):
    # ai-toolkit (Civitai's trainer) writes "minimaxh3image/lora" for MiniMax-H3-Image: the same family, no warning
    state = base_state()
    ait, _, _ = adapter_file(tmp_path, state, name="a.safetensors",
                             meta={"modelspec.architecture": "minimaxh3image/lora"})
    cfg = cfg_of(row(ait))
    assert not _errors(cfg, H3ImageArch()) and not _warnings(cfg, H3ImageArch())
    # still another family for MiniMax H3 (the video model), refused as the trainer's own spelling is
    assert any("made for MiniMax-H3-Image" in e for e in _errors(cfg, H3Arch()))
    assert M._spec_base("Wan2.2_14B/lora") == M._spec_base("wan22_14b") == "wan2214b"
    assert M._spec_base(None) == M._spec_base("") == ""


def test_no_two_known_families_differ_only_in_punctuation():
    from rulztrainer.archs import _ARCHS

    seen: dict[str, str] = {}
    for cls in _ARCHS.values():
        if cls.modelspec:
            raw = cls.modelspec.split("/")[0].strip().lower()
            assert seen.setdefault(M._spec_base(cls.modelspec), raw) == raw, (cls.modelspec, seen)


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


def test_sample_model_zero_fit_is_refused_and_never_stamped(tmp_path):
    """The sampling model follows the training model's rule: a file that fits none of it stops the load (no model
    comes back, and the one the loader built is not stamped); a partial fit is a warning."""
    state = base_state()
    _lora_file(tmp_path / "far.safetensors", "blocks.7.attn.x", torch.randn(2, D), torch.randn(D, 2), 1.0)
    near, _, _ = adapter_file(tmp_path, state, name="near.safetensors")
    built = []

    def load_any(path, device, quant="auto", models_dir="models"):
        built.append(installed(state))
        return built[-1]

    arch = FakeArch()
    arch.load_any_transformer = load_any
    for rs in ([row(tmp_path / "far.safetensors")], [row(near), row(tmp_path / "far.safetensors")]):
        with pytest.raises(ValueError, match="far.safetensors.*none of its 1 entries.*sampling model"):
            M.load_sample(arch, cfg_of(*rs), "sample.safetensors", "cpu")
        assert M.stamp(built[-1]) is None and not M.notes(built[-1])  # (the second: after a file that fitted)
    t = {"diffusion_model.layers.0.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.0.q.lora_up.weight": torch.randn(D, 2),
         "diffusion_model.layers.5.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.5.q.lora_up.weight": torch.randn(D, 2)}
    save_file(t, str(tmp_path / "part.safetensors"))
    m = M.load_sample(arch, cfg_of(row(tmp_path / "part.safetensors")), "sample.safetensors", "cpu")
    assert any("1 of its 2 entries" in n and "sampling model" in n for n in M.notes(m))
    M.require_merged(m, cfg_of(row(tmp_path / "part.safetensors")))


def test_a_sampling_model_that_cannot_load_puts_the_training_model_back():
    """A refused sampling model (the round's samples / probe fail and training goes on): the training copies moved to
    the CPU for it go back to their devices, and the error reaches the caller."""
    from rulztrainer.trainer import Trainer

    moves = []

    class Model(nn.Module):
        def to(self, *a, **k):
            moves.append(str(a[0]))
            return self

    m = Model()
    tr = Trainer.__new__(Trainer)
    tr.cfg = SimpleNamespace(sample_model_path="sample.safetensors")
    tr.replicas, tr.block_swap = [(m, None, "cuda:1")], None
    tr.side_devices = lambda: ["cuda:1"]
    tr.status = SimpleNamespace(update=lambda **k: None)
    tr._park_vae = lambda: None

    def refused():
        raise ValueError("merge_loras: Merge LoRA 1 (far.safetensors): none of its 1 entries matches a layer")

    tr._get_sample_model = refused
    with pytest.raises(ValueError, match="far.safetensors"):
        with tr._sampling_slots(m, 3):
            pass
    assert moves == ["cpu", "cuda:1"]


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


def _noticing_trainer(cfg, arch=None):
    from rulztrainer.trainer import Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.arch = cfg, arch or FakeArch()
    data = {}
    tr.status = SimpleNamespace(data=data, update=lambda **k: data.update(k))
    return tr, data


def test_the_monitor_notice_holds_each_merge_warning_once_and_the_bad_fit_first(tmp_path):
    """status merge_notice: the header checks' warnings, then what the load found, before them; whole sentences, and a
    text-encoder warning (which both give, in two wordings) once."""
    state = base_state()
    t = {"diffusion_model.layers.0.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.0.q.lora_up.weight": torch.randn(D, 2),
         "diffusion_model.layers.5.q.lora_down.weight": torch.randn(2, D),
         "diffusion_model.layers.5.q.lora_up.weight": torch.randn(D, 2),
         "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": torch.randn(2, D),
         "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight": torch.randn(D, 2)}
    save_file(t, str(tmp_path / "part.safetensors"))
    zero, _, _ = adapter_file(tmp_path, state, name="zero.safetensors")
    rs = [row(tmp_path / "part.safetensors"), row(zero, 0.0)]
    tr, data = _noticing_trainer(cfg_of(*rs))
    tr._merge_preflight(tr.cfg)
    first = data["merge_notice"]
    assert "strength 0 merges nothing." in first and first.count("text-encoder entries") == 1
    assert data["merged_loras"]
    m = load(rs, state)
    tr._merge_loaded(m, "the training model")
    text = data["merge_notice"]
    assert text.startswith("Merge LoRA 1 (part.safetensors): 1 of its 2 entries match no layer")
    assert text.endswith(". " + first) and text.count("text-encoder entries") == 1
    tr._merge_loaded(m, "the training model")  # (the same warnings again)
    assert data["merge_notice"] == text


def test_a_merge_without_warnings_shows_no_notice(tmp_path):
    state = base_state()
    path, _, _ = adapter_file(tmp_path, state)
    tr, data = _noticing_trainer(cfg_of(row(path, 0.75)))
    tr._merge_preflight(tr.cfg)
    tr._merge_loaded(load([row(path, 0.75)], state), "the training model")
    assert data["merged_loras"] and "merge_notice" not in data


def test_a_rented_run_s_status_keeps_the_merge_notice():
    from rulztrainer.app import remoterun

    out = remoterun.clean({"run_id": "r1", "merge_notice": "Merge LoRA 1 (a.safetensors): x.", "secret": "no"}, "job")
    assert out["merge_notice"] == "Merge LoRA 1 (a.safetensors): x." and "secret" not in out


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


# ---------------------------------------------------------------- kohya-named norm offsets (SDXL)


class Resnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.GroupNorm(2, 8)
        self.conv1 = nn.Conv2d(8, 8, 3, padding=1)


class DownBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnets = nn.ModuleList([Resnet()])


class SdxlUnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_blocks = nn.ModuleList([DownBlock()])
        self.conv_norm_out = nn.GroupNorm(2, 8)


class SdxlLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = SdxlUnet()


def _sdxl_like():
    torch.manual_seed(0)
    m = SdxlLike().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape) * 0.1)
    return m


def test_kohya_named_norm_offsets_land_on_the_unet_norms(tmp_path):
    g = torch.Generator().manual_seed(21)
    off = {"down_blocks.0.resnets.0.norm1": {"w_norm": torch.randn(8, generator=g),
                                             "b_norm": torch.randn(8, generator=g)},
           "conv_norm_out": {"diff": torch.randn(8, generator=g), "diff_b": torch.randn(8, generator=g)}}
    kohya = {f"lora_unet_{mod.replace('.', '_')}.{kind}": t for mod, d in off.items() for kind, t in d.items()}
    dotted = {f"diffusion_model.unet.{mod}.{kind}": t for mod, d in off.items() for kind, t in d.items()}
    save_file(kohya, str(tmp_path / "k.safetensors"))
    save_file(dotted, str(tmp_path / "d.safetensors"))
    base = _sdxl_like()
    k = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "k.safetensors", 0.5)), _sdxl_like)
    d = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "d.safetensors", 0.5)), _sdxl_like)
    assert not M.notes(k)  # (every entry landed: no partial fit)
    for mod, kinds in off.items():
        for kind, t in kinds.items():
            attr = "bias" if kind in ("b_norm", "diff_b") else "weight"
            want = getattr(base.unet.get_submodule(mod), attr) + 0.5 * t
            got = getattr(k.unet.get_submodule(mod), attr)
            assert torch.allclose(got, want, atol=1e-6), (mod, kind)
            assert torch.equal(got, getattr(d.unet.get_submodule(mod), attr))
    # the sampling-only path now applies a kohya-named norm's `diff` too (ComfyUI does)
    side = _sdxl_like()
    assert L.attach_extra_lora(side, str(tmp_path / "k.safetensors"), 0.5) == 1
    L.set_extras_enabled(side, True)
    assert torch.allclose(side.unet.conv_norm_out.weight, k.unet.conv_norm_out.weight, atol=1e-6)


class Clash(nn.Module):
    def __init__(self):
        super().__init__()
        self.a_norm = nn.LayerNorm(8)


class ClashUnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.x = Clash()  # unet.x.a_norm -> x_a_norm
        self.x_a = nn.Module()
        self.x_a.norm = nn.LayerNorm(8)  # unet.x_a.norm -> x_a_norm too
        self.n = nn.LayerNorm(8)


def _clash():
    m = nn.Module()
    m.unet = ClashUnet()
    return m


def test_an_ambiguous_kohya_norm_stem_is_an_error(tmp_path):
    save_file({"lora_unet_x_a_norm.w_norm": torch.randn(8)}, str(tmp_path / "amb.safetensors"))
    with pytest.raises(ValueError, match="Ambiguous kohya module names"):
        M.load_merged(FakeArch(), cfg_of(row(tmp_path / "amb.safetensors")), _clash)
    # (only a stem a file asks for: another norm of the same model still lands)
    save_file({"lora_unet_n.w_norm": torch.ones(8)}, str(tmp_path / "n.safetensors"))
    m = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "n.safetensors")), _clash)
    assert torch.allclose(m.unet.n.weight, torch.full((8,), 2.0))


class LayerNormClash(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_a = nn.Linear(8, 8)  # unet.x_a -> kohya x_a
        self.x = nn.Module()
        self.x.a = nn.LayerNorm(8)  # unet.x.a -> kohya x_a too
        self.n = nn.LayerNorm(8)
        self.lin = nn.Linear(8, 8)


def _layer_norm_clash():
    torch.manual_seed(5)
    m = nn.Module()
    m.unet = LayerNormClash()  # SDXL's unet. facade
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape) * 0.1)
    return m


@pytest.mark.parametrize("kind,shape", [("b_norm", (8,)), ("diff_b", (8,)), ("w_norm", (8, 8)), ("diff", (8, 8))])
def test_a_kohya_norm_offset_on_a_stem_a_layer_shares_is_an_error(tmp_path, kind, shape):
    """A Linear unet.x_a and a norm unet.x.a are both kohya's x_a: a weight or bias offset for x_a is refused, even one
    whose shape fits the Linear (it is not merged into the Linear); a LoRA on x_a (a layer's change) still lands on
    the Linear, and offsets on names nothing else shares (the norm n, the Linear lin) land."""
    g = torch.Generator().manual_seed(73)
    save_file({f"lora_unet_x_a.{kind}": torch.randn(*shape, generator=g)}, str(tmp_path / "amb.safetensors"))
    with pytest.raises(ValueError, match="Ambiguous kohya module names: unet.x_a and unet.x.a"):
        M.load_merged(FakeArch(), cfg_of(row(tmp_path / "amb.safetensors")), _layer_norm_clash)
    down, up = torch.randn(2, 8, generator=g), torch.randn(8, 2, generator=g)
    wn, bn, lb = torch.randn(8, generator=g), torch.randn(8, generator=g), torch.randn(8, generator=g)
    save_file({"lora_unet_x_a.lora_down.weight": down, "lora_unet_x_a.lora_up.weight": up,
               "lora_unet_x_a.alpha": torch.tensor(2.0), "lora_unet_n.w_norm": wn, "lora_unet_n.b_norm": bn,
               "lora_unet_lin.diff_b": lb}, str(tmp_path / "ok.safetensors"))
    base = _layer_norm_clash().unet
    top = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "ok.safetensors", 0.5)), _layer_norm_clash)
    assert not M.notes(top)  # (every entry landed)
    m = top.unet
    assert torch.allclose(m.x_a.weight, base.x_a.weight + 0.5 * (up @ down), atol=1e-6)  # alpha 2 / rank 2
    assert torch.allclose(m.n.weight, base.n.weight + 0.5 * wn, atol=1e-6)
    assert torch.allclose(m.n.bias, base.n.bias + 0.5 * bn, atol=1e-6)
    assert torch.allclose(m.lin.bias, base.lin.bias + 0.5 * lb, atol=1e-6)
    for p in ("x.a.weight", "x.a.bias", "x_a.bias", "lin.weight"):
        assert torch.equal(m.get_parameter(p), base.get_parameter(p)), p


# ---------------------------------------------------------------- nothing quantized again for nothing


def _q_file(tmp_path):
    """fit.safetensors: a LoRA on layers.0.ff (fits) and one on layers.0.q made for another shape (misses);
    zero.safetensors: a LoRA on layers.1.out (fits), for a row at strength 0."""
    g = torch.Generator().manual_seed(31)
    save_file({"diffusion_model.layers.0.ff.lora_down.weight": torch.randn(2, D, generator=g),
               "diffusion_model.layers.0.ff.lora_up.weight": torch.randn(2 * D, 2, generator=g),
               "diffusion_model.layers.0.q.lora_down.weight": torch.randn(2, 2 * D, generator=g),
               "diffusion_model.layers.0.q.lora_up.weight": torch.randn(D, 2, generator=g)},
              str(tmp_path / "fit.safetensors"))
    save_file({"diffusion_model.layers.1.out.lora_down.weight": torch.randn(2, 2 * D, generator=g),
               "diffusion_model.layers.1.out.lora_up.weight": torch.randn(D, 2, generator=g)},
              str(tmp_path / "zero.safetensors"))
    return [row(tmp_path / "fit.safetensors"), row(tmp_path / "zero.safetensors", 0.0)]


def _spy(monkeypatch, name):
    calls = []
    real = getattr(Q, name)

    def spy(*a, **k):
        calls.append(a[1] if len(a) > 1 else k.get("fmt"))
        return real(*a, **k)

    monkeypatch.setattr(Q, name, spy)
    return calls


@pytest.mark.parametrize("where", ["install", "finish"])
def test_a_quantized_layer_nothing_merges_into_is_not_quantized_again(tmp_path, monkeypatch, where):
    """A change that misses its layer (another shape) or a row at strength 0: the layer keeps the bytes it loaded with
    (no dequantize-quantize round trip); the strength-0 row still counts as fitting (not refused)."""
    state = base_state()
    rows = _q_file(tmp_path)
    qstate = {k: (Q.quantize_weight(v, "int8") if k.endswith(".weight") and v.dim() == 2 else v)
              for k, v in state.items()}
    if where == "install":  # the file holds the layers quantized: install_state hands each to the merge
        calls = _spy(monkeypatch, "quantize_weight")
        m = load(rows, qstate, quant="auto")
    else:  # quantized by the loader before the finish: apply_pending
        calls = []

        def loader():
            mod = float_model(state)
            Q.quantize_module_linears(mod, "int8", min_dim=16)
            calls[:] = [_spy(monkeypatch, "quantize_weight")]
            return mod

        m = M.load_merged(FakeArch(), cfg_of(*rows), loader)
        calls = calls[0]
    assert calls == ["int8"]  # layers.0.ff only
    for name in ("layers.0.q", "layers.1.out"):
        mod = m.get_submodule(name)
        assert isinstance(mod, Q.QuantLinear) and mod.fmt == "int8"
        want = qstate[name + ".weight"] if where == "install" else Q.quantize_weight(state[name + ".weight"], "int8")
        assert torch.equal(mod.qdata, want.qdata) and torch.equal(mod.scale, want.scale), name
    assert any("1 of its 2 entries" in n and "layers.0.q" in n for n in M.notes(m))
    assert not any("zero.safetensors" in n for n in M.notes(m))


@pytest.mark.parametrize("installer", ["install_state", "pan2"])
def test_a_merged_file_quantized_layer_is_quantized_once_when_the_format_falls_back(tmp_path, monkeypatch, installer):
    """int8 layers in the file, quant int8_convrot, in_features 48 (not a multiple of 256): the merged layer comes back
    from the merge as plain int8 (quantize_rows' fallback) and the install (install_state, PAN 2's own) does not
    quantize it a second time."""
    from rulztrainer.pan2 import single_file as pan2_sf

    state = base_state()
    rows = _q_file(tmp_path)[:1]
    qstate = {k: (Q.quantize_weight(v, "int8") if k.endswith(".weight") and v.dim() == 2 else v)
              for k, v in state.items()}
    deq = {k: (v.dequantize(torch.float32) if isinstance(v, Q.QuantWeight) else v) for k, v in qstate.items()}
    flt = load(rows, deq, quant="none")

    def pan2_loader():
        with torch.device("meta"):
            m = Tiny()
        pan2_sf.install(m, copy(qstate), "int8_convrot", torch.float32, min_dim=16)
        return m.eval()

    requant = _spy(monkeypatch, "requantize")
    quant = _spy(monkeypatch, "quantize_weight")
    got = load(rows, qstate, quant="int8_convrot") if installer == "install_state" else \
        M.load_merged(FakeArch(), cfg_of(*rows), pan2_loader)
    assert len(requant) == 6 and quant == ["int8_convrot"]  # the 6 unmerged layers' format change; the merged once
    mod = got.layers[0].ff
    assert isinstance(mod, Q.QuantLinear) and mod.fmt == "int8"
    want = Q.quantize_weight(flt.layers[0].ff.weight.float(), "int8_convrot")
    assert want.fmt == "int8" and torch.equal(mod.qdata, want.qdata) and torch.equal(mod.scale, want.scale)


# ---------------------------------------------------------------- convs: DoRA axis, LoKr shapes, Conv1d / Conv3d


class Convs(nn.Module):
    def __init__(self):
        super().__init__()
        self.sq = nn.Conv2d(4, 4, 3)
        self.wide = nn.Conv2d(4, 8, 3)
        self.patch_embedding = nn.Conv3d(4, 6, (1, 2, 2), stride=(1, 2, 2))
        self.c1 = nn.Conv1d(4, 6, 3)


def _convs():
    torch.manual_seed(4)
    return Convs().eval()


def test_conv_dora_input_axis_is_per_input_channel(tmp_path):
    """A 1-D DoRA scale on a conv: the input axis has in_channels norms (w.shape[1]), not in x kh x kw."""
    g = torch.Generator().manual_seed(41)
    base = _convs()
    hint = {"rulztrainer_dora": "input axis: <stem>.dora_scale [1, in], ComfyUI's weight_decompose"}

    def conv_file(name, mod, meta):
        w = base.get_submodule(mod).weight.detach()
        down, up = torch.randn(2, 4, 3, 3, generator=g) * 0.3, torch.randn(w.shape[0], 2, 1, 1, generator=g) * 0.3
        dora = 1 + 0.2 * torch.rand(4, generator=g)
        _lora_file(tmp_path / name, mod, down, up, 2.0, dora, meta)
        delta = (up.flatten(1) @ down.flatten(1)).reshape(w.shape)
        calc = w + delta
        norm = calc.transpose(0, 1).reshape(4, -1).norm(dim=1).reshape(1, 4, 1, 1) + EPS
        return w, calc * (dora.reshape(1, 4, 1, 1) / norm)

    _, want_sq = conv_file("sq.safetensors", "sq", hint)  # square [4, 4, 3, 3]: the file says "input"
    _, want_wide = conv_file("wide.safetensors", "wide", {})  # [8, 4, 3, 3]: [4] can only be the input axis
    assert not _errors(cfg_of(row(tmp_path / "wide.safetensors")))
    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "sq.safetensors"), row(tmp_path / "wide.safetensors")),
                        _convs)
    assert torch.allclose(got.sq.weight, want_sq, atol=1e-5)
    assert torch.allclose(got.wide.weight, want_wide, atol=1e-5)


def comfy_lokr(w1, w2, shape):
    """ComfyUI 0.45.0's LoKr change, unscaled (comfy/weight_adapter/lokr.py calculate_weight, written out): w1 gets
    two kernel dims only when w2 is 4-D, then torch.kron(w1, w2).reshape(weight.shape)."""
    if len(w2.shape) == 4:
        w1 = w1.unsqueeze(2).unsqueeze(2)
    return torch.kron(w1, w2).reshape(shape)


def test_conv_lokr_with_a_decomposed_second_factor(tmp_path):
    """LyCORIS' non-Tucker conv LoKr: w1 [2, 2], w2 = w2_a @ w2_b kept 2-D ([out2, in2 x kh x kw]): ComfyUI's
    kron(w1, w2).reshape(weight.shape); a 4-D w2_b ([r, in2, kh, kw], some tools) is read too: w2 is then the 4-D
    product, which ComfyUI's formula takes with w1 [2, 2, 1, 1]."""
    g = torch.Generator().manual_seed(43)
    base = _convs()
    w = base.wide.weight.detach()  # [8, 4, 3, 3]
    w1, w2a, w2b = torch.randn(2, 2, generator=g), torch.randn(4, 3, generator=g), torch.randn(3, 18, generator=g)
    save_file({"diffusion_model.wide.lokr_w1": w1, "diffusion_model.wide.lokr_w2_a": w2a,
               "diffusion_model.wide.lokr_w2_b": w2b, "diffusion_model.wide.alpha": torch.tensor(1.5)},
              str(tmp_path / "flat.safetensors"))
    save_file({"diffusion_model.wide.lokr_w1": w1, "diffusion_model.wide.lokr_w2_a": w2a,
               "diffusion_model.wide.lokr_w2_b": w2b.reshape(3, 2, 3, 3), "diffusion_model.wide.alpha":
               torch.tensor(1.5)}, str(tmp_path / "four.safetensors"))
    comfy = comfy_lokr(w1, w2a @ w2b, w.shape) * (1.5 / 3)  # alpha / w2_b's rank
    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "flat.safetensors")), _convs)
    assert torch.allclose(got.wide.weight, w + comfy, atol=1e-5)
    four = comfy_lokr(w1, (w2a @ w2b).reshape(4, 2, 3, 3), w.shape) * (1.5 / 3)
    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "four.safetensors")), _convs)
    assert torch.allclose(got.wide.weight, w + four, atol=1e-5)
    from safetensors.torch import load_file

    # (the sampling path's parser reads the 4-D w2_b instead of failing on the matmul)
    kind, _, w2, _ = L.parse_comfy_lora(load_file(str(tmp_path / "four.safetensors")))["wide"]
    assert kind == "lokr" and tuple(w2.shape) == (4, 2, 3, 3)


def test_lora_and_lokr_on_conv1d_and_conv3d(tmp_path):
    g = torch.Generator().manual_seed(47)
    base = _convs()
    w3, w1d = base.patch_embedding.weight.detach(), base.c1.weight.detach()  # [6, 4, 1, 2, 2], [6, 4, 3]
    d3, u3 = torch.randn(2, 4, 1, 2, 2, generator=g), torch.randn(6, 2, 1, 1, 1, generator=g)
    d1, u1 = torch.randn(2, 4, 3, generator=g), torch.randn(6, 2, 1, generator=g)
    save_file({"diffusion_model.patch_embedding.lora_down.weight": d3,
               "diffusion_model.patch_embedding.lora_up.weight": u3,
               "diffusion_model.patch_embedding.alpha": torch.tensor(1.0),
               "diffusion_model.c1.lora_down.weight": d1, "diffusion_model.c1.lora_up.weight": u1},
              str(tmp_path / "lora.safetensors"))
    k1, k2 = torch.randn(2, 2, generator=g), torch.randn(3, 2, 1, 2, 2, generator=g)
    kc = torch.randn(3, 2, 3, generator=g)  # a Conv1d's full w2 [out2, in2, k]
    save_file({"diffusion_model.patch_embedding.lokr_w1": k1, "diffusion_model.patch_embedding.lokr_w2": k2,
               "diffusion_model.c1.lokr_w1": k1.clone(), "diffusion_model.c1.lokr_w2": kc},
              str(tmp_path / "lokr.safetensors"))
    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "lora.safetensors", 0.7)), _convs)
    assert not M.notes(got)
    assert torch.allclose(got.patch_embedding.weight,
                          w3 + 0.7 * 0.5 * (u3.flatten(1) @ d3.flatten(1)).reshape(w3.shape), atol=1e-5)
    assert torch.allclose(got.c1.weight, w1d + 0.7 * (u1.flatten(1) @ d1.flatten(1)).reshape(w1d.shape), atol=1e-5)
    assert isinstance(got.patch_embedding, nn.Conv3d) and isinstance(got.c1, nn.Conv1d)
    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "lokr.safetensors")), _convs)
    assert not M.notes(got)
    # ComfyUI's formula: a 5-D / 3-D w2 leaves w1 2-D (kron pads it with leading 1s), then the product is reshaped to
    # the weight; not the kernel-aligned kron(w1 [2, 2, 1, ...], w2)
    want3, want1 = comfy_lokr(k1, k2, w3.shape), comfy_lokr(k1, kc, w1d.shape)
    assert not torch.allclose(want3, torch.kron(k1[:, :, None, None, None], k2), atol=1e-3)
    assert not torch.allclose(want1, torch.kron(k1[:, :, None], kc), atol=1e-3)
    assert torch.allclose(got.patch_embedding.weight, w3 + want3, atol=1e-5)
    assert torch.allclose(got.c1.weight, w1d + want1, atol=1e-5)

    class Patched(nn.Module):  # the families' load: a meta model filled by install_state (its Linear quantized)
        def __init__(self):
            super().__init__()
            self.patch_embedding = nn.Conv3d(4, 6, (1, 2, 2), stride=(1, 2, 2))
            self.head = nn.Linear(D, D)

    flat = {"patch_embedding.weight": w3.clone(), "patch_embedding.bias": torch.zeros(6),
            "head.weight": torch.randn(D, D, generator=g), "head.bias": torch.zeros(D)}

    def meta_loader():
        with torch.device("meta"):
            m = Patched()
        sf.install_state(m, copy(flat), "int8", torch.float32, min_dim=16)
        return m

    got = M.load_merged(FakeArch(), cfg_of(row(tmp_path / "lora.safetensors", 0.7)), meta_loader)
    assert isinstance(got.head, Q.QuantLinear) and isinstance(got.patch_embedding, nn.Conv3d)
    assert torch.allclose(got.patch_embedding.weight,
                          w3 + 0.7 * 0.5 * (u3.flatten(1) @ d3.flatten(1)).reshape(w3.shape), atol=1e-5)
    assert any("1 of its 2 entries" in n and "c1" in n for n in M.notes(got))  # (no Conv1d in this one)


def test_a_1x1_conv_lokr_on_a_linear_merges_as_comfyui_reshapes_it(tmp_path):
    """A LoKr whose w2 is a 1x1 conv's [o2, i2, 1, 1] on a Linear (layers.0.ff [2D, D], not square): ComfyUI gives w1
    two kernel dims, takes kron ([2D, D, 1, 1]) and reshapes it to the Linear's [2D, D]; w1 decomposed, so alpha / its
    rank scales it."""
    state = base_state()
    g = torch.Generator().manual_seed(67)
    w = state["layers.0.ff.weight"]  # [2D, D]
    w1a, w1b = torch.randn(2, 2, generator=g), torch.randn(2, 2, generator=g)
    w2 = torch.randn(D, D // 2, 1, 1, generator=g) * 0.3
    save_file({"diffusion_model.layers.0.ff.lokr_w1_a": w1a, "diffusion_model.layers.0.ff.lokr_w1_b": w1b,
               "diffusion_model.layers.0.ff.lokr_w2": w2, "diffusion_model.layers.0.ff.alpha": torch.tensor(3.0)},
              str(tmp_path / "k.safetensors"))
    assert not _errors(cfg_of(row(tmp_path / "k.safetensors")))
    got = load([row(tmp_path / "k.safetensors", 0.8)], state)
    assert not M.notes(got)
    want = w + 0.8 * (3.0 / 2) * comfy_lokr(w1a @ w1b, w2, w.shape)  # alpha / dim, dim = w1_b.shape[0]
    assert torch.allclose(got.layers[0].ff.weight, want, atol=1e-5)
    assert torch.equal(got.layers[0].q.weight, state["layers.0.q.weight"])


def test_a_1d_dora_on_lokr_is_decided_by_the_layer(tmp_path):
    """A LoKr stem's layer shape is not in the header: an unhinted 1-D DoRA scale passes the checks and the load
    decides (a non-square layer: by its size; a square one: refused there)."""
    state = base_state()
    g = torch.Generator().manual_seed(53)
    w = state["layers.0.ff.weight"]  # [2D, D]
    w1, w2 = torch.randn(2, 2, generator=g) * 0.3, torch.randn(D, D // 2, generator=g) * 0.3
    dora = 1 + 0.2 * torch.rand(D, generator=g)  # [in]
    save_file({"diffusion_model.layers.0.ff.lokr_w1": w1, "diffusion_model.layers.0.ff.lokr_w2": w2,
               "diffusion_model.layers.0.ff.dora_scale": dora}, str(tmp_path / "ff.safetensors"))
    assert not _errors(cfg_of(row(tmp_path / "ff.safetensors")))
    got = load([row(tmp_path / "ff.safetensors")], state).layers[0].ff.weight
    assert torch.allclose(got, comfy_decompose(w, torch.kron(w1, w2), dora[None], 1.0), atol=1e-5)
    w2q = torch.randn(D // 2, D // 2, generator=g)  # layers.0.q: [D, D], square
    save_file({"diffusion_model.layers.0.q.lokr_w1": w1, "diffusion_model.layers.0.q.lokr_w2": w2q,
               "diffusion_model.layers.0.q.dora_scale": dora}, str(tmp_path / "q.safetensors"))
    assert not _errors(cfg_of(row(tmp_path / "q.safetensors")))
    with pytest.raises(ValueError, match="1-D on a square layer"):
        load([row(tmp_path / "q.safetensors")], state)


# ---------------------------------------------------------------- the family's converter must carry the file whole


class ConvArch(FakeArch):
    """A family whose LoRA converter rewrites one fused layer (layers.0.qq: q's LoRA under another name)."""

    @staticmethod
    def extra_lora_converter(state):
        out = {}
        for k, v in state.items():
            if ".layers.0.qq." not in k:
                out[k] = v.clone() if k.endswith("layers.1.q.lora_up.weight") else v  # (a padded / rebuilt factor)
            elif k.endswith((".lora_down.weight", ".lora_up.weight", ".alpha")):
                out[k.replace(".qq.", ".q.")] = v  # (everything else of qq is left out, as Qwen-Image 2.1's does)
        return out


def test_a_converter_that_loses_part_of_a_file_is_refused(tmp_path):
    state = base_state()
    g = torch.Generator().manual_seed(59)
    down, up = torch.randn(2, D, generator=g), torch.randn(D, 2, generator=g)

    def f(name, extra):
        t = {"diffusion_model.layers.0.qq.lora_down.weight": down, "diffusion_model.layers.0.qq.lora_up.weight": up,
             **extra}
        save_file(t, str(tmp_path / name))
        return [row(tmp_path / name)]

    plain = load(f("plain.safetensors", {}), state, arch=ConvArch())
    assert torch.allclose(plain.layers[0].q.weight, state["layers.0.q.weight"] + up @ down, atol=1e-5)
    for name, extra in (("dora.safetensors", {"diffusion_model.layers.0.qq.dora_scale": torch.ones(D, 1)}),
                        ("diff.safetensors", {"diffusion_model.layers.0.qq.diff_b": torch.ones(D)}),
                        ("lokr.safetensors", {"diffusion_model.layers.0.qq.lokr_w1": torch.ones(2, 2),
                                              "diffusion_model.layers.0.qq.lokr_w2": torch.ones(D // 2, D // 2)})):
        with pytest.raises(ValueError, match="conversion of LoRA files drops diffusion_model.layers.0.qq"):
            load(f(name, extra), state, arch=ConvArch())
    # a DoRA scale on factors the converter rebuilt (Ideogram 4's padded to_q / to_k / to_v)
    _lora_file(tmp_path / "rebuilt.safetensors", "layers.1.q", down, up, 2.0, torch.ones(D, 1))
    with pytest.raises(ValueError, match="rewrites the LoRA factors diffusion_model.layers.1.q.dora_scale"):
        load([row(tmp_path / "rebuilt.safetensors")], state, arch=ConvArch())
    _lora_file(tmp_path / "rebuilt_plain.safetensors", "layers.1.q", down, up, 2.0)
    load([row(tmp_path / "rebuilt_plain.safetensors")], state, arch=ConvArch())


def _read(tmp_path, name, t, arch_cls):
    save_file(t, str(tmp_path / name))
    return M._read_file(0, row(tmp_path / name), SimpleNamespace(extra_lora_converter=arch_cls.extra_lora_converter))


def test_the_real_converters(tmp_path):
    """Qwen-Image 2.1 (gate_up split), Ideogram 4 (to_q / to_k / to_v padded into qkv) and FIBO (fused parts split,
    norms renamed): what they carry whole merges, what they would lose is refused."""
    from rulztrainer.archs import FiboArch, Ideogram4Arch, QwenImage21Arch

    g = torch.Generator().manual_seed(61)
    q = "diffusion_model.transformer_blocks.0.img_mlp.gate_up"
    lora = {f"{q}.lora_down.weight": torch.randn(2, 8, generator=g),
            f"{q}.lora_up.weight": torch.randn(16, 2, generator=g), f"{q}.alpha": torch.tensor(2.0)}
    got = _read(tmp_path, "q.safetensors", lora, QwenImage21Arch)
    assert {c.name for c in got.changes} == {"transformer_blocks.0.img_mlp.gate_layer",
                                             "transformer_blocks.0.img_mlp.proj"}
    for extra in ({f"{q}.dora_scale": torch.ones(16, 1)}, {f"{q}.diff_b": torch.ones(16)},
                  {f"{q}.lokr_w1": torch.ones(2, 2), f"{q}.lokr_w2": torch.ones(8, 4)}):
        with pytest.raises(ValueError, match="drops"):
            _read(tmp_path, "q2.safetensors", {**lora, **extra}, QwenImage21Arch)
    i = "diffusion_model.layers.0.attention.to_q"
    ilora = {f"{i}.lora_A.weight": torch.randn(2, 8, generator=g), f"{i}.lora_B.weight": torch.randn(8, 2, generator=g)}
    assert [c.name for c in _read(tmp_path, "i.safetensors", ilora, Ideogram4Arch).changes] == [
        "layers.0.attention.to_q"]
    with pytest.raises(ValueError, match="rewrites the LoRA factors"):
        _read(tmp_path, "i2.safetensors", {**ilora, f"{i}.dora_scale": torch.ones(8, 1)}, Ideogram4Arch)
    a = "diffusion_model.transformer_blocks.0.attention"
    fibo = {f"{a}.qkv.lora_down.weight": torch.randn(2, 8, generator=g),
            f"{a}.qkv.lora_up.weight": torch.randn(24, 2, generator=g), f"{a}.qkv.diff_b": torch.randn(24, generator=g),
            f"{a}.q_norm.diff": torch.randn(8, generator=g)}
    got = _read(tmp_path, "f.safetensors", fibo, FiboArch)
    assert {(c.name, c.what) for c in got.changes} == {
        *((f"transformer_blocks.0.attention.to_{p}", w) for p in "qkv" for w in ("delta", "bias")),
        ("transformer_blocks.0.attention.norm_q", "diff")}
    bias = {c.name: c.tensor for c in got.changes if c.what == "bias"}
    assert torch.equal(bias["transformer_blocks.0.attention.to_k"], fibo[f"{a}.qkv.diff_b"][8:16])
