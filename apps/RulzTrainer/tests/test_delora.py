"""DeLoRA (network_type delora): the forward against PEFT 0.22.0's formula, the saved file as an exact plain LoRA at
scale 1 in every format (with lora_alpha != lora_rank), the plain-LoRA load of that file, the refusal to load a file
into a DeLoRA layer, mirroring, the training state's native file and a resume that equals an uninterrupted run."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import delora as D  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402

FORMATS = ("comfy", "peft", "folded", "comfy_ab", "kohya")


def peft_forward(base, x, A, B, lam, r, w_norm):
    """PEFT 0.22.0 DeloraLinear.forward, line by line (module_dropout off)."""
    base_out = base(x)
    h = nn.functional.linear(x * w_norm, A)
    An = torch.clamp(A.norm(dim=1), min=1e-4)
    Bn = torch.clamp(B.norm(dim=0), min=1e-4)
    scaling = (lam / r) / (An * Bn)
    h = h * scaling
    h = nn.functional.linear(h, B)
    return base_out + h


def make(in_f=48, out_f=64, rank=8, alpha=3.0, lam=15.0, quant=None, seed=0, trained=True):
    torch.manual_seed(seed)
    lin = nn.Linear(in_f, out_f)
    base = lin if quant is None else Q.QuantLinear(Q.quantize_weight(lin.weight.data, quant, group=16), lin.bias.data,
                                                   torch.float32, int8_matmul=False)
    m = L.LoRALinear(base, rank, alpha, kind="delora", delora_lambda=lam)
    if trained:
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            m.delora_B.copy_(torch.randn(out_f, rank, generator=g) * 0.05)
            m.delora_A.add_(torch.randn(rank, in_f, generator=g) * 0.1)
            m.delora_lambda.fill_(lam * 0.8)
    return m, base


def test_the_wrapper_starts_as_peft_does():
    m, base = make(trained=False)
    assert m.kind == "delora" and m.scale == 1.0
    assert set(m.adapter_params()) == {"delora_A", "delora_B", "delora_lambda"}
    assert m.delora_A.shape == (8, 48) and m.delora_B.shape == (64, 8) and m.delora_lambda.shape == (1,)
    assert float(m.delora_lambda) == 15.0 and float(m.delora_B.abs().max()) == 0.0
    bound = 1 / (48 ** 0.5)  # kaiming-uniform a = sqrt(5): the bound is 1 / sqrt(fan_in)
    assert float(m.delora_A.abs().max()) <= bound + 1e-6 and float(m.delora_A.abs().max()) > bound / 2
    assert torch.allclose(m.delora_w_norm, base.weight.norm(dim=0))
    x = torch.randn(3, 48)
    assert torch.equal(m(x), base(x))  # B = 0: the layer alone
    # the other kinds carry no DeLoRA state
    plain = L.LoRALinear(nn.Linear(48, 64), 8, 8.0)
    assert plain.delora_w_norm is None and plain.delora_A.numel() == 0 and "delora_A" not in plain.adapter_params()


def test_the_forward_is_pefts_forward_and_the_delta_is_pefts_delta():
    m, base = make()
    x = torch.randn(5, 48)
    with torch.no_grad():
        ours = m(x)
        ref = peft_forward(base, x, m.delora_A, m.delora_B, m.delora_lambda, 8, m.delora_w_norm)
    assert torch.allclose(ours, ref, atol=1e-5, rtol=1e-5)
    delta = D.reference_delta(m.delora_A.double(), m.delora_B.double(), m.delora_lambda.double(), 8,
                              m.delora_w_norm.double())
    assert torch.allclose(m.delta_weight().double(), delta, atol=1e-5)
    assert torch.allclose(ours, base(x) + x @ m.delta_weight().t(), atol=1e-5)
    # multiplier 0 is the frozen layer alone, 0.5 half the change
    m.multiplier = 0.0
    assert torch.equal(m(x), base(x))
    m.multiplier = 0.5
    assert torch.allclose(m(x), base(x) + 0.5 * x @ m.delta_weight().t(), atol=1e-5)


def test_the_clamp_keeps_a_zero_b_finite_and_gives_it_a_gradient():
    m, base = make(trained=False)
    x = torch.randn(4, 48)
    m(x).pow(2).sum().backward()
    for part, p in m.adapter_params().items():
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()), part
    assert float(m.delora_B.grad.abs().max()) > 0  # B moves off zero on the first step
    assert float(m.delora_lambda.grad.abs()) == 0  # while B is zero the change is zero: lambda has no gradient yet


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_file_is_an_exact_plain_lora_at_scale_one(fmt):
    m, base = make(alpha=3.0)  # lora_alpha 3 != rank 8: the file must not use alpha / rank
    delta = m.delta_weight().double()
    inj = {"blocks.0.q": m}
    sd = L.export_state_dict(inj, torch.float32, fmt)
    if fmt == "kohya":
        up, down = sd["lora_unet_blocks_0_q.lora_up.weight"], sd["lora_unet_blocks_0_q.lora_down.weight"]
        assert float(sd["lora_unet_blocks_0_q.alpha"]) == 8.0
    elif fmt == "comfy":
        up, down = sd["diffusion_model.blocks.0.q.lora_up.weight"], sd["diffusion_model.blocks.0.q.lora_down.weight"]
        assert float(sd["diffusion_model.blocks.0.q.alpha"]) == 8.0
    elif fmt == "peft":
        up, down = sd["transformer.blocks.0.q.lora_B.weight"], sd["transformer.blocks.0.q.lora_A.weight"]
        assert not any(k.endswith(".alpha") for k in sd)
    else:
        up, down = sd["diffusion_model.blocks.0.q.lora_B.weight"], sd["diffusion_model.blocks.0.q.lora_A.weight"]
    assert up.shape == (64, 8) and down.shape == (8, 48)
    assert torch.allclose((up.double() @ down.double()), delta, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("fmt", FORMATS)
def test_saved_metadata_and_the_converted_load_into_a_plain_lora(fmt, tmp_path):
    m, base = make(alpha=3.0, lam=12.0)
    path = tmp_path / "a.safetensors"
    L.save_lora({"blocks.0.q": m}, path, metadata={"ss_steps": "7", "rulztrainer_trained_as": "inherited"},
                dtype=torch.float32, fmt=fmt)
    meta = L.read_metadata(path)
    assert meta["rulztrainer_network"] == "lora"
    assert json.loads(meta["rulztrainer_trained_as"]) == {"kind": "delora", "rank": 8, "delora_lambda": 12.0}
    if fmt == "kohya":
        assert meta["ss_network_module"] == "networks.lora" and float(meta["ss_network_alpha"]) == 8.0
    if fmt == "peft":
        assert json.loads(meta["lora_adapter_metadata"])["transformer.lora_alpha"] == 8.0
    if fmt == "folded":
        assert json.loads(meta[L.FOLDED_ALPHA_KEY]) == {"blocks.0.q": 8.0}
    # a plain LoRA wrapper (any alpha) reads the file and acts as the DeLoRA layer does
    plain = L.LoRALinear(base, 8, 5.0)  # a config's lora_alpha 5 != the file's
    assert L.load_lora_weights({"blocks.0.q": plain}, path) == 1
    x = torch.randn(4, 48)
    with torch.no_grad():
        assert torch.allclose(plain(x), m(x), atol=1e-5, rtol=1e-4)
    assert torch.allclose(plain.delta_weight(), m.delta_weight(), atol=1e-5)


@pytest.mark.parametrize("dtype,tol", [("bf16", 2e-2), ("fp16", 2e-3)])
def test_low_precision_saves_stay_within_their_tolerance(dtype, tol, tmp_path):
    m, base = make()
    path = tmp_path / "a.safetensors"
    L.save_lora({"lin": m}, path, dtype=dtype, fmt="comfy")
    st = load_file(str(path))
    delta = (st["diffusion_model.lin.lora_up.weight"].float() @ st["diffusion_model.lin.lora_down.weight"].float())
    assert float((delta - m.delta_weight()).norm() / m.delta_weight().norm()) < tol


def test_loading_a_file_into_a_delora_layer_raises(tmp_path):
    m, base = make()
    path = tmp_path / "a.safetensors"
    L.save_lora({"lin": m}, path, dtype=torch.float32, fmt="comfy")
    fresh, _ = make(trained=False)
    with pytest.raises(ValueError, match="plain LoRA"):
        L.load_lora_weights({"lin": fresh}, path)
    assert float(fresh.delora_B.abs().max()) == 0.0


def test_a_soup_and_a_posthoc_average_do_not_inherit_the_trained_as_key(tmp_path):
    from rulztrainer import posthoc_ema, soup

    files = []
    for i in range(2):
        m, _ = make(seed=i)
        f = tmp_path / f"c_{(i + 1) * 100:06d}.safetensors"
        L.save_lora({"lin": m}, f, metadata={"ss_steps": str((i + 1) * 100)}, dtype=torch.float32, fmt="comfy")
        files.append(f)
    out = tmp_path / "soup.safetensors"
    soup.make_soup([str(f) for f in files], out, rank=0)
    assert "rulztrainer_trained_as" not in L.read_metadata(out)
    ema = tmp_path / "ema.safetensors"
    posthoc_ema.make_ema([str(f) for f in files], ema, beta=0.9)
    assert "rulztrainer_trained_as" not in L.read_metadata(ema)
    # and the soup acts as the files' own scale says (alpha = rank -> 1): an exact average of the deltas
    st = load_file(str(out))
    got = st["diffusion_model.lin.lora_up.weight"].float() @ st["diffusion_model.lin.lora_down.weight"].float()
    want = sum(make(seed=i)[0].delta_weight() for i in range(2)) / 2
    assert float((got - want).norm() / want.norm()) < 1e-2  # (the soup saves bf16)


def test_mirror_and_state_copy_lambda_and_the_column_norms():
    src, base = make(seed=3)
    dst, _ = make(trained=False, seed=9)
    dst.delora_w_norm = dst.delora_w_norm * 2.0  # another base's norms: the copy must replace them
    L.mirror_lora({"lin": src}, {"lin": dst})
    assert torch.equal(dst.delora_A, src.delora_A) and torch.equal(dst.delora_lambda, src.delora_lambda)
    assert torch.equal(dst.delora_w_norm, src.delora_w_norm)
    state = L.lora_state({"lin": src})
    assert torch.equal(state["lin"]["w_norm"], src.delora_w_norm)
    snap = L.lora_snapshots(state)
    d2, _ = make(trained=False, seed=11)
    L.mirror_lora(snap, {"lin": d2})
    assert torch.allclose(d2.delta_weight(), src.delta_weight())
    # a snapshot saves as the same plain LoRA
    a = L.export_state_dict({"lin": src}, torch.float32, "comfy")
    b = L.export_state_dict(snap, torch.float32, "comfy")
    assert all(torch.equal(a[k], b[k]) for k in a)
    # a plain wrapper mirrored from a delora one becomes delora (a race switches kinds that way)
    plain = L.LoRALinear(base, 8, 8.0)
    L.mirror_lora({"lin": src}, {"lin": plain})
    assert plain.kind == "delora" and torch.allclose(plain.delta_weight(), src.delta_weight())


def test_the_column_norms_come_from_the_dequantized_weight():
    m, base = make(quant="int8_convrot")
    assert torch.allclose(m.delora_w_norm, Q.dequantize(base.qw, torch.float32).norm(dim=0)
                          if hasattr(Q, "dequantize") else base.dequantized(torch.float32).norm(dim=0))
    x = torch.randn(4, 48)
    with torch.no_grad():
        assert torch.allclose(m(x), base(x) + x @ m.delta_weight().t(), atol=1e-4)


def test_every_part_has_one_param_group_and_the_ema_holds_all_three():
    from rulztrainer.ema import LoraEMA

    m, _ = make()
    inj = {"lin": m}
    groups = L.lora_param_groups(inj, 1e-3)
    flat = [p for g in groups for p in g["params"]]
    assert len(flat) == 3 and {id(p) for p in flat} == {id(p) for p in m.adapter_params().values()}
    ema = LoraEMA(inj, 0.9)
    assert sorted(ema.keys) == ["lin.delora_A", "lin.delora_B", "lin.delora_lambda"]
    before = m.delta_weight().clone()
    with torch.no_grad():
        for p in m.adapter_params().values():
            p.mul_(1.1)
    ema.update(1)
    with ema.applied():
        avg = m.delta_weight().clone()
    assert not torch.allclose(avg, before) and torch.allclose(m.delta_weight(), m.delta_weight())


def test_native_file_round_trip_continues_exactly(tmp_path):
    m, _ = make(seed=4)
    other, _ = make(trained=False, seed=5)
    other.delora_w_norm = torch.zeros_like(other.delora_w_norm)
    path = tmp_path / D.NATIVE_FILE
    assert D.save_native({"lin": m}, path) == 1
    with safe_open(str(path), "pt") as f:
        assert set(f.keys()) == {"lin.delora_A", "lin.delora_B", "lin.delora_lambda", "lin.delora_w_norm"}
        assert json.loads(f.metadata()["rulztrainer_trained_as"])["kind"] == "delora"
    assert D.load_native({"lin": other}, path) == 1
    for part, p in m.adapter_params().items():
        assert torch.equal(other.adapter_params()[part], p)
    assert torch.equal(other.delora_w_norm, m.delora_w_norm)
    with pytest.raises(ValueError, match="adapter_native"):
        D.load_native({"lin": other}, tmp_path / "missing" / D.NATIVE_FILE)


def test_a_resume_keeps_the_runs_starting_lambda_in_later_files(tmp_path):
    m, _ = make(seed=6, lam=15.0)
    path = tmp_path / D.NATIVE_FILE
    D.save_native({"lin": m}, path)
    resumed, _ = make(trained=False, seed=6, lam=7.0)  # resumed with another configured start
    D.load_native({"lin": resumed}, path)
    assert resumed.delora_init == 15.0
    out = tmp_path / "after.safetensors"
    L.save_lora({"lin": resumed}, out, dtype=torch.float32)
    with safe_open(str(out), "pt") as f:
        assert json.loads(f.metadata()["rulztrainer_trained_as"])["delora_lambda"] == 15.0


def _train(steps, opt_name="adamw", seed=0, start=None, ema=True):
    """A toy: one DeLoRA layer trained to match a target map; returns (layer, optimizer, ema)."""
    from rulztrainer.ema import LoraEMA

    torch.manual_seed(seed)
    lin = nn.Linear(32, 24)
    m = L.LoRALinear(lin, 4, 4.0, kind="delora", delora_lambda=3.0)
    target = torch.randn(24, 32) * 0.3
    xs = torch.randn(steps + 40, 6, 32)
    return m, target, xs, LoraEMA({"lin": m}, 0.9) if ema else None


def test_a_resume_equals_an_uninterrupted_run_ema_included(tmp_path):
    from rulztrainer.ema import LoraEMA

    def run(n_first, n_total, resume_dir=None):
        m, target, xs, _ = _train(n_total)
        opt = torch.optim.AdamW(L.lora_param_groups({"lin": m}, 1e-2), lr=1e-2)
        ema = LoraEMA({"lin": m}, 0.9)
        step = 0
        if resume_dir is not None:
            D.load_native({"lin": m}, resume_dir / D.NATIVE_FILE)
            st = torch.load(resume_dir / "opt.pt", weights_only=True)
            opt.load_state_dict(st["opt"])
            ema.load_state_dict(st["ema"])
            step = st["step"]
        for i in range(step, n_total):
            if resume_dir is None and i == n_first:
                resume = tmp_path / "state"
                resume.mkdir(exist_ok=True)
                D.save_native({"lin": m}, resume / D.NATIVE_FILE)
                torch.save({"opt": opt.state_dict(), "ema": ema.state_dict(), "step": i}, resume / "opt.pt")
            loss = (m(xs[i]) - xs[i] @ (m.base.weight + target).t() - m.base.bias).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema.update(1)
        with ema.applied():
            return m.delta_weight().clone(), ema

    full, _ = run(5, 12)
    (tmp_path / "state").mkdir(exist_ok=True)
    resumed, _ = run(5, 12, tmp_path / "state")
    assert torch.equal(full, resumed)


# ---------------------------------------------------------------- optimizers, validation and the trainer's own paths

OPTIMIZERS = ["adamw", "adafactor", "muon", "normuon", "came", "automagic3", "automagic5", "keel5", "keel5_fb", "keel3",
              "keel3_fb"]  # (adamw8bit needs a CUDA device for bitsandbytes: not run here)


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_every_optimizer_moves_all_three_parts_and_stays_finite(name):
    """B alone has a gradient on step 1 (B = 0 makes the change zero whatever A and lambda are), so A and lambda move
    from the second step on; Keel5's first step only measures its reference."""
    from rulztrainer.config import TrainConfig
    from rulztrainer.trainer import build_optimizer

    torch.manual_seed(0)
    base = nn.Linear(64, 48)
    m = L.LoRALinear(base, 8, 8.0, kind="delora", delora_lambda=15.0)
    inj = {"l": m}
    cfg = TrainConfig(optimizer=name, learning_rate=1e-3)
    opt = build_optimizer(cfg, L.lora_param_groups(inj, 1e-3), pairs=L.lora_pairs(inj))
    start = {k: v.detach().clone() for k, v in m.adapter_params().items()}
    target = torch.randn(48, 64) * 0.02
    for _ in range(4):
        x = torch.randn(16, 64)
        loss = (m(x) - x @ (base.weight + target).t() - base.bias).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for part, p in m.adapter_params().items():
        assert bool(torch.isfinite(p).all()), (name, part)
        assert not torch.equal(p, start[part]), (name, part, "did not move")


def test_the_strength_reaches_lambda_s_size_at_once_and_stays_there():
    """The measurement the docs quote: B's direction is normalized once B is non-zero, so after the first step the
    change already has about lambda / sqrt(rank x in) of ||W|| (the change's Frobenius norm is about lambda x rms(w_norm) /
    sqrt(rank) when the components are spread); later steps turn its direction, they do not grow it."""
    torch.manual_seed(0)
    in_f, out_f, r, lam = 256, 192, 16, 15.0
    base = nn.Linear(in_f, out_f)
    m = L.LoRALinear(base, r, r, kind="delora", delora_lambda=lam)
    opt = torch.optim.AdamW(L.lora_param_groups({"l": m}, 1e-3), lr=1e-3)
    wnorm = float(base.weight.norm())
    target = torch.randn(out_f, 4) @ torch.randn(4, in_f) * 0.02
    sizes = {}
    for i in range(1, 101):
        x = torch.randn(32, in_f)
        loss = (m(x) - x @ (base.weight + target).t() - base.bias).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (1, 10, 100):
            sizes[i] = float(m.delta_weight().norm())
    expected = lam / (r * in_f) ** 0.5 * wnorm  # lambda x ||W|| / sqrt(rank x in): components spread evenly
    for i, s in sizes.items():
        assert 0.3 * expected < s < 3.0 * expected, (i, s, expected)
    print("delora strength (||delta||_F / lambda, / ||W||_F) after 1, 10, 100 steps:",
          {i: (round(s / lam, 4), round(s / wnorm, 4)) for i, s in sizes.items()})


def _cfg(**kw):
    from rulztrainer.config import TrainConfig

    return TrainConfig(network_type="delora", **kw)


def test_validation_accepts_delora_and_refuses_what_cannot_work():
    _cfg().validate_delora()  # defaults pass
    for kw, why in (({"delora_lambda": 0.0}, "delora_lambda"), ({"dora": True}, "dora"), ({"finetune": True}, "fine-tune"),
                    ({"lora_plus_ratio": 16.0}, "lora_plus_ratio"),
                    ({"optimizer": "keel5", "keel_face_gain": 1.0, "learning_rate": 1e-4}, "keel_face_gain"),
                    ({"optimizer": "hull", "hull_rho": 0.01}, "hull")):
        with pytest.raises(ValueError, match=why):
            cfg = _cfg(**kw)
            cfg.validate_delora()
            cfg.validate_hull()
    cfg = _cfg(lora_alpha=3.0, lora_rank=8)  # alpha is ignored, not refused
    cfg.validate_delora()
    from rulztrainer.config import alpha_scaled_lora

    assert not alpha_scaled_lora(cfg)


def test_a_race_refuses_a_delora_configuration():
    from rulztrainer import race

    cfg = _cfg(race=True, race_configs=[{"name": "a"}, {"name": "b", "network_type": "lora"}],
               probe_every=10, face_refs=["x.png"], steps=100)
    with pytest.raises(ValueError, match="cannot be raced"):
        race.validate(cfg)


def test_weight_noise_acts_on_a_and_b_and_leaves_lambda():
    from rulztrainer import weightnoise as W
    from rulztrainer.config import weight_noise_reason

    m, _ = make()
    tensors = W.adapter_tensors({"l": m})
    assert {id(t) for t in tensors} == {id(m.delora_A), id(m.delora_B)}
    assert weight_noise_reason(_cfg()) == ""
    before = m.delora_lambda.detach().clone()
    W.apply_weight_noise(tensors, 0.05, "relative", seed=1, step=3)
    assert torch.equal(m.delora_lambda, before)


def test_the_expert_pair_keeps_every_delora_tensor_on_the_adapter_device():
    from rulztrainer.wan22 import pair

    assert {"delora_A", "delora_B", "delora_lambda"} <= set(pair.ADAPTER_PARTS)
    m, _ = make()
    assert len(pair.adapter_tensors(nn.ModuleList([m]))) >= 3


def test_plain_kind_maps_the_converted_kinds_only():
    assert L.plain_kind("delora") == "lora" and L.plain_kind("oft") == "oft" and L.plain_kind("lokr") == "lokr"
    assert "delora" in L.CONVERTED_KINDS and "delora" in L.KINDS


# the trainer's own save / resume paths on a tiny MOSS model, with the default weight average on

TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, freq_dim=16, latent_channels=128)
TARGETS = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]


def _tiny(seed=0, alpha=3.0):
    from rulztrainer.moss.model import MOSSImageTransformer

    torch.manual_seed(seed)
    model = MOSSImageTransformer(**TINY)
    inj = L.inject_lora(model, 4, alpha, TARGETS, kind="delora", delora_lambda=7.0)
    return model, inj


def _trainer(tmp_path, inj, model):
    from rulztrainer import archs
    from rulztrainer.config import TrainConfig
    from rulztrainer.ema import LoraEMA
    from rulztrainer.trainer import Status, Trainer

    t = Trainer.__new__(Trainer)
    t.cfg = TrainConfig(job_name="t", output_dir=str(tmp_path), network_type="delora", lora_rank=4, lora_alpha=3.0,
                        lora_save_dtype="fp32", delora_lambda=7.0)  # lora_ema stays at its default, 0.98
    t.job_dir = tmp_path
    t.arch = archs.arch_by_name("moss_image")
    t.status = Status(tmp_path / "status.json")
    t.dp = t.balancer = t.race = None
    t.pair = None
    t.res_stage = 0
    t.replicas = [(model, inj, "cpu")]
    t.ema = LoraEMA(inj, t.cfg.lora_ema)
    t.resumed_ema = None
    return t


def _perturb(inj, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in inj.values():
            m.delora_B.copy_(torch.randn(m.delora_B.shape, generator=g) * 0.05)
            m.delora_A.add_(torch.randn(m.delora_A.shape, generator=g) * 0.05)
            m.delora_lambda.mul_(0.9)


def test_the_trainer_saves_the_default_average_as_a_plain_lora_and_the_state_resumes_exactly(tmp_path):
    import random

    from rulztrainer.trainer import build_optimizer, build_scheduler

    model, inj = _tiny()
    t = _trainer(tmp_path, inj, model)
    _perturb(inj, 1)
    t.ema.update(images=20)
    _perturb(inj, 2)  # raw weights have moved on from the average
    raw = {n: {k: v.detach().clone() for k, v in m.adapter_params().items()} for n, m in inj.items()}
    path = t.save(inj, 10)  # saves the average, in the file at scale 1
    st = load_file(str(path))
    meta = L.read_metadata(path)
    assert meta["ss_network_alpha"] == "4.0" and meta["ss_network_dim"] == "4"  # rank, not lora_alpha 3
    assert json.loads(meta["rulztrainer_trained_as"]) == {"kind": "delora", "rank": 4, "delora_lambda": 7.0}
    name = next(iter(inj))
    with t.ema.applied():
        want = inj[name].delta_weight()
    up, down = st[f"diffusion_model.{name}.lora_up.weight"], st[f"diffusion_model.{name}.lora_down.weight"]
    assert float(st[f"diffusion_model.{name}.alpha"]) == 4.0
    assert torch.allclose(up @ down, want, atol=1e-6)
    assert all(torch.equal(p, raw[n][k]) for n, m in inj.items() for k, p in m.adapter_params().items())
    # the state: raw weights in the native file, the average beside them
    opt = build_optimizer(t.cfg.__class__(optimizer="adamw"), L.lora_param_groups(inj, 1e-3))
    sched = build_scheduler(t.cfg, opt)
    gen, rng = torch.Generator().manual_seed(0), random.Random(0)
    state = t.save_state(10, inj, opt, sched, gen, rng)
    assert (state / D.NATIVE_FILE).is_file() and (state / "lora.safetensors").is_file()
    model2, inj2 = _tiny(seed=5)
    t2 = _trainer(tmp_path, inj2, model2)
    opt2 = build_optimizer(t.cfg.__class__(optimizer="adamw"), L.lora_param_groups(inj2, 1e-3))
    t2.load_state(state, inj2, opt2, build_scheduler(t.cfg, opt2), gen, rng)
    assert all(torch.equal(p, raw[n][k]) for n, m in inj2.items() for k, p in m.adapter_params().items())
    assert all(torch.equal(inj2[n].delora_w_norm, inj[n].delora_w_norm) for n in inj)
    from rulztrainer.ema import LoraEMA

    ema2 = LoraEMA(inj2, 0.98)
    ema2.load_state_dict(t2.resumed_ema)
    assert all(torch.equal(x, y) for x, y in zip(ema2.shadow, t.ema.shadow))
    # a state folder without the native file refuses clearly
    (state / D.NATIVE_FILE).unlink()
    with pytest.raises(ValueError, match="adapter_native"):
        t2.load_state(state, inj2, opt2, build_scheduler(t.cfg, opt2), gen, rng)


def test_resume_from_a_lora_file_refuses_for_delora(tmp_path):
    model, inj = _tiny()
    t = _trainer(tmp_path, inj, model)
    path = t.save(inj, 10)
    with pytest.raises(ValueError, match="resume_state"):
        t._load_resume_lora(inj, path)


def test_check_state_paths_wants_the_native_file(tmp_path):
    from rulztrainer.runplan import check_state_paths

    state = tmp_path / "state_000010"
    state.mkdir()
    (state / "train_state.pt").write_bytes(b"x")
    (state / "lora.safetensors").write_bytes(b"x")
    cfg = _cfg(resume_state=str(state), output_dir=str(tmp_path / "out"), job_name="j")
    with pytest.raises(ValueError, match="adapter_native"):
        check_state_paths(cfg)
    (state / D.NATIVE_FILE).write_bytes(b"x")
    check_state_paths(cfg)  # complete now
    plain = _cfg(resume_state=str(state), output_dir=str(tmp_path / "out"), job_name="j")
    plain.network_type = "lora"
    check_state_paths(plain)  # an old two-file state stays complete for the other kinds


def test_the_loratest_and_checkrun_read_a_delora_run_as_a_plain_lora():
    from rulztrainer import loratest

    cfg = {"network_type": "delora", "lora_rank": 8, "lora_alpha": 3.0, "dora": False}
    assert loratest._cfg_get(cfg, "network_type") == "lora"
    out = loratest.trainer_cfg_dict(cfg)
    assert out["network_type"] == "lora" and out["lora_alpha"] == 8.0
    assert loratest._cfg_get({}, "network_type") == "lora"


def test_the_model_card_calls_it_a_lora_trained_as_delora():
    from rulztrainer import modelcard

    header = {"rulztrainer_trained_as": json.dumps({"kind": "delora", "rank": 8, "delora_lambda": 15.0})}
    assert modelcard._network(header, {}) == ("lora", "LoRA (trained as DeLoRA)")
    assert modelcard._network({}, {"network_type": "delora"})[1] == "LoRA (trained as DeLoRA)"
    assert "rulztrainer_trained_as" in modelcard.HEADER_KEYS


def test_sdxl_and_anima_refuse_delora_and_the_first_step_is_already_full_size():
    from rulztrainer import capabilities

    cfg = _cfg()
    assert "network_type" in capabilities.violations("sdxl", cfg)
    assert "network_type" in capabilities.violations("anima", cfg)
    # the change's size is fixed by lambda from the first step on (the columns of B only have to pass the 1e-4 floor):
    # ||delta||_F ~ lambda * ||W||_F / sqrt(r * in) for random directions, whatever the learning rate
    torch.manual_seed(0)
    base = nn.Linear(256, 192)
    m = L.LoRALinear(base, 16, 16.0, kind="delora", delora_lambda=15.0)
    for scale in (1e-2, 1.0):
        with torch.no_grad():
            m.delora_B.copy_(torch.randn_like(m.delora_B) * scale)
        got = float(m.delta_weight().norm())
        want = 15.0 * float(base.weight.norm()) / (16 * 256) ** 0.5
        assert abs(got / want - 1) < 0.25, (scale, got, want)
