"""Wan 2.2 A14B's expert pair (rulztrainer.wan22.pair): routing on the 1000-step grid, the sigma draw inside an
expert's range, the switch schedule, swaps that leave the adapters where they are, and an idle expert that no allowed
optimizer moves. Tiny random experts on the CPU."""
import pytest
import torch

from rulztrainer import lora as lora_mod
from rulztrainer.config import TrainConfig
from rulztrainer.wan22.model import Wan22Transformer
from rulztrainer.wan22 import pair as P

torch.set_num_threads(1)
TINY = dict(patch_size=(1, 2, 2), in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=16,
            num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32, cross_attn_norm=True, eps=1e-6)
BOUNDARIES = (0.875, 0.9)


def tiny_pair(boundary=0.875, seed=0):
    torch.manual_seed(seed)
    high, low = Wan22Transformer(**TINY), Wan22Transformer(**TINY)
    return P.WanExpertPair(high, low, boundary, "cpu")


def expert_names(model, prefix=""):
    from rulztrainer.archs import Wan22Arch

    names = Wan22Arch().lora_module_names(model, ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"], None)
    return [prefix + n for n in names]


def inject(pair, experts=("high", "low"), rank=4):
    names = [n for e in experts for n in expert_names(pair.expert(e), e + ".")]
    injected = lora_mod.inject_lora(pair, rank, float(rank), [], names=names)
    with torch.no_grad():  # a non-zero up so a step changes the output (and moments build up)
        for m in injected.values():
            m.lora_up.weight.normal_(0, 0.01)
    pair.home_adapters()
    return injected


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_routing_every_grid_step(boundary):
    from rulztrainer.wan22.routing import expert_of_sigma, expert_of_timestep

    kb = round(boundary * 1000)
    pair = tiny_pair(boundary)
    for k in range(1, 1001):
        want = "high" if k >= kb else "low"
        assert P.expert_of_step(k, boundary) == want
        for dtype in (torch.float32, torch.float64):
            sigma = torch.tensor([k / 1000], dtype=dtype)
            assert expert_of_sigma(float(sigma), boundary) == want, (k, dtype)
            assert pair.expert_for(sigma) == want, (k, dtype)  # the sigma as the trainer draws it
            t = sigma * 1000.0  # the timestep the trainer passes, and back
            assert pair._route(t) == want and expert_of_timestep(t, boundary) == want, (k, dtype)
            assert expert_of_sigma(float(t) / 1000, boundary) == want, (k, dtype)
        assert pair.expert_for(k / 1000) == want
    assert P.grid_range("high", boundary) == (kb, 1000)
    assert P.grid_range("low", boundary) == (1, kb - 1)


def test_a_continuous_sigma_just_under_the_boundary_is_low():
    from rulztrainer.wan22.routing import expert_of_sigma
    from rulztrainer.wan22.sampler import sample_sigmas

    s = sample_sigmas(67, 5.0)
    under = [float(v) for v in s if 0.8995 <= float(v) < 0.9]
    assert under and all(expert_of_sigma(v, 0.9) == "low" for v in under)  # 0.89958: low, as diffusers routes it
    assert expert_of_sigma(0.89958, 0.9) == "low"
    assert expert_of_sigma(torch.tensor(0.9, dtype=torch.float32), 0.9) == "high"  # float32 0.9 = 0.89999998


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_sampler_cfg_and_pair_expert_agree(boundary):
    """The sampler picks each step's CFG by the expert the pair runs for that very call: a high step runs one model
    call (CFG 1), a low step two (CFG 2), whatever the schedule, the edge steps included."""
    from rulztrainer.wan22.sampler import sample, sample_sigmas

    pair = tiny_pair(boundary)
    calls = []

    class Spy(torch.nn.Module):
        latent_channels = 4
        boundary = pair.boundary

        def expert_for(self, sigma):
            return pair.expert_for(sigma)

        def forward(self, x, t, *a, **k):
            calls.append((float(t), pair._route(t)))
            return torch.zeros_like(x, dtype=torch.float32)

    for steps, shift in ((67, 5.0), (40, 12.0), (4, 5.0), (151, 5.0)):
        calls.clear()
        sigmas = sample_sigmas(steps, shift)
        sample(Spy(), torch.zeros(1, 4, 32), None, torch.zeros(1, 4, 32), None, width=32, height=32, steps=steps,
               cfg=1.0, cfg_high=1.0, cfg_low=2.0, boundary=boundary, sigmas=sigmas, device="cpu")
        per_step: dict = {}
        for t, expert in calls:
            per_step.setdefault(t, []).append(expert)
        for t, experts in per_step.items():
            assert len(set(experts)) == 1
            assert len(experts) == (1 if experts[0] == "high" else 2), (steps, t, experts)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_lightning_sigmas_route_high_high_low_low(boundary):
    s = torch.linspace(1, 0, 5)
    sigmas = 5.0 * s / (1 + 4.0 * s)
    assert P.lightning_steps_note(sigmas, boundary) == "high, high, low, low"


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("expert", ["high", "low"])
@pytest.mark.parametrize("buckets", [0, 7])
def test_expert_sigmas_stay_in_range(boundary, expert, buckets):
    from rulztrainer.trainer import TimestepStrata

    gen = torch.Generator().manual_seed(1)
    strata = TimestepStrata(buckets) if buckets else None
    s = torch.cat([P.expert_sigmas(64, gen, expert, boundary, strata) for _ in range(40)])
    assert s.dtype == torch.float32
    k = (s.double() * 1000).round()
    assert torch.allclose(k, s.double() * 1000, atol=1e-3)  # on the grid
    lo, hi = P.grid_range(expert, boundary)
    assert int(k.min()) >= lo and int(k.max()) <= hi
    pair = tiny_pair(boundary)
    assert {pair.expert_for(v.reshape(1)) for v in s} == {expert}
    # uniform: both halves of the range are drawn about equally
    mid = (lo + hi) / 2
    share = float((k < mid).double().mean())
    assert 0.35 < share < 0.65


def test_draw_sigmas_expert_range_one_sigma_per_step_with_pairing():
    from rulztrainer.trainer import draw_sigmas

    cfg = TrainConfig(optimizer="keel", keel_pair_sigma=True)
    gen = torch.Generator().manual_seed(3)
    s1, step_sigma = draw_sigmas(cfg, 2, gen, 0.0, 16, None, None, None, expert=("low", 0.875))
    s2, _ = draw_sigmas(cfg, 2, gen, 0.0, 16, None, step_sigma, None, expert=("low", 0.875))
    assert torch.equal(s1, s2) and float(s1.max()) < 0.875
    cfg = TrainConfig(optimizer="adamw", timestep_shift=3.0, sigma_min=0.2, sigma_max=0.3)
    s, none = draw_sigmas(cfg, 200, gen, 2.0, 16, None, None, None, expert=("high", 0.875))
    assert none is None and float(s.min()) >= 0.875  # no shift / sigma bounds move it out of the range


def test_expert_schedule():
    got = [P.expert_at(s, "both", 3) for s in range(8)]
    assert got == ["high"] * 3 + ["low"] * 3 + ["high"] * 2
    assert {P.expert_at(s, "low", 3) for s in range(8)} == {"low"}
    assert {P.expert_at(s, "high", 1) for s in range(8)} == {"high"}
    assert P.stretch_position(7, "both", 3) == {"expert": "high", "in_stretch": 1}
    with pytest.raises(ValueError):
        P.expert_at(0, "middle", 3)


def test_set_active_moves_frozen_tensors_only(monkeypatch):
    pair = tiny_pair()
    injected = inject(pair)
    adapters = {id(p) for p in lora_mod.lora_parameters(injected)}
    before = [id(p) for p in pair.parameters()]
    pair.set_active("high")
    assert pair.active == "high" and pair.swaps == 1
    pair.set_active("high")
    assert pair.swaps == 1  # a no-op
    # the selective move, with the CPU standing in for both devices: every tensor is "elsewhere", and each move is
    # recorded (adapters to the adapter device, everything else, buffers too, to the expert's device)
    pair.low.register_buffer("probe_buffer", torch.zeros(3))
    moves = {}

    def record(t, device):
        if t.numel():  # (a wrapper's inactive kinds are empty tensors)
            moves[t.data_ptr()] = str(device)
        return t

    monkeypatch.setattr(P, "_same_device", lambda t, device: False)
    monkeypatch.setattr(P, "_to", record)
    P.move_frozen(pair.low, "cuda:7", "cuda:0")
    low_params = {p.data_ptr(): id(p) for p in pair.low.parameters() if p.numel()}
    assert set(low_params) <= set(moves)
    for ptr, pid in low_params.items():
        assert moves[ptr] == ("cuda:0" if pid in adapters else "cuda:7")
    assert sum(1 for w in moves.values() if w == "cuda:0") == sum(
        1 for n, m in injected.items() if n.startswith("low.") for _ in m.adapter_params())
    assert moves[pair.low.probe_buffer.data_ptr()] == "cuda:7"
    assert [id(p) for p in pair.parameters()] == before  # every Parameter object kept (the optimizer holds them)


def test_a_failed_swap_leaves_no_expert_active_and_a_retry_moves_again(monkeypatch):
    pair = tiny_pair()
    inject(pair)
    pair.set_active("high")
    moves = []

    def failing(module, device, adapter_device):  # a fake GPU: the moves are recorded, the low one runs out of memory
        moves.append((module is pair.low, str(device)))
        if module is pair.low and str(device) != "cpu":
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return 0

    monkeypatch.setattr(P, "move_frozen", failing)
    monkeypatch.setattr(pair, "home", torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # (no empty_cache on this CPU)
    with pytest.raises(torch.OutOfMemoryError):
        pair.set_active("low")
    assert pair.active is None  # not "high": the high expert already went to the CPU
    moves.clear()
    pair.set_active("high")  # the retry does the whole move, not a no-op
    assert pair.active == "high" and moves == [(True, "cpu"), (False, "cuda:0")]
    # a render that failed half-way through a swap still puts the training expert back
    moves.clear()
    with pytest.raises(torch.OutOfMemoryError), torch.no_grad(), pair.sampling():
        pair(torch.randn(1, 4, 4, 4), torch.tensor(300.0), torch.randn(1, 8, 32))
    assert pair.active == "high" and moves[-1] == (False, "cuda:0")


def test_forward_routes_and_refuses_inactive_expert_in_training():
    pair = tiny_pair()
    inject(pair)
    pair.set_active("high")
    x, text = torch.randn(1, 4, 4, 4), torch.randn(1, 8, 32)
    out = pair(x, torch.tensor([950.0]), text)
    ref = pair.high(x, torch.tensor([950.0]), text)
    assert torch.equal(out, ref)
    with pytest.raises(RuntimeError, match="not on the GPU"):
        pair(x, torch.tensor([300.0]), text)
    with pytest.raises(ValueError, match="both sides"):
        pair(torch.randn(2, 4, 4, 4), torch.tensor([950.0, 300.0]), torch.randn(2, 8, 32))
    with torch.no_grad(), pair.sampling():
        pair(x, torch.tensor(300.0), text)
        assert pair.active == "low"
    assert pair.active == "high"  # the training expert is back


def test_gradient_checkpointing_reaches_both_experts():
    pair = tiny_pair()
    pair.gradient_checkpointing = True
    assert pair.high.gradient_checkpointing and pair.low.gradient_checkpointing and pair.gradient_checkpointing
    assert not hasattr(pair, "layers") and not hasattr(pair, "split_tail_modules")


def test_split_adapter_and_names_double():
    pair = tiny_pair()
    single = expert_names(pair.high)
    injected = inject(pair)
    assert len(injected) == 2 * len(single)
    parts = P.split_adapter(injected)
    assert sorted(parts["high"]) == sorted(single) and sorted(parts["low"]) == sorted(single)
    pair2 = tiny_pair()
    assert len(inject(pair2, ("high",))) == len(single)
    with pytest.raises(ValueError):
        P.split_adapter({"blocks.0.self_attn.q": None})


def test_arch_lora_names_for_the_pair():
    """The family's own lookup (archs.py, the model builder's) gives both experts' blocks, 2x one expert's."""
    from rulztrainer import archs

    if "wan22_14b" not in archs._ARCHS:
        pytest.skip("Wan22A14BArch is not registered yet")
    arch = archs._ARCHS["wan22_14b"]()
    pair = tiny_pair()
    targets = list(arch.default_targets)
    names = arch.lora_module_names(pair, targets, None)
    single = archs.Wan22Arch().lora_module_names(pair.high, targets, None)
    assert len(names) == 2 * len(single)
    assert {n.split(".", 1)[0] for n in names} == {"high", "low"}
    assert sorted(P.strip_expert(n) for n in names if n.startswith("high.")) == sorted(single)
    some = arch.lora_module_names(pair, targets, [1])
    assert some and all(n.split(".")[2] == "1" for n in some)


# Read from the real files' safetensors headers on 2026-12-02 (HTTP range requests, no weights):
# lightx2v/Wan2.2-Lightning T2V-A14B V1.1 low_noise_model, T2V high_noise_model and I2V-A14B V1 high_noise_model each
# hold 1200 keys over 400 modules (diffusion_model.<module>.lora_down.weight / lora_up.weight / alpha); the sha256 of
# their sorted module names, one per line (identical for the three files):
LIGHTNING_MODULES_SHA256 = "05890498a54203c404d12b70dc20416b477a65ded40351b901099c9c31479939"
# Comfy-Org/Wan_2.2_ComfyUI_Repackaged wan2.2_t2v_high_noise_14B_fp16 (and the i2v one): 40 blocks, block 0's weights
COMFY_BLOCK0_WEIGHTS = ("cross_attn.k", "cross_attn.o", "cross_attn.q", "cross_attn.v", "ffn.0", "ffn.2",
                        "self_attn.k", "self_attn.o", "self_attn.q", "self_attn.v", "cross_attn.norm_k",
                        "cross_attn.norm_q", "self_attn.norm_k", "self_attn.norm_q", "norm3")


def test_saved_names_are_lightning_and_comfy_module_names():
    """Every module the pair's adapter saves (prefix stripped: diffusion_model.<module>.lora_down/up/alpha) is a
    module of the real Lightning LoRA (exactly its 400) and a weight of ComfyUI's expert files."""
    import hashlib

    with torch.device("meta"):
        expert = Wan22Transformer(patch_size=(1, 2, 2), in_channels=16, out_channels=16, num_attention_heads=40,
                                  attention_head_dim=128, num_layers=40, ffn_dim=13824, freq_dim=256, text_dim=4096)
    high, low = expert_names(expert, "high."), expert_names(expert, "low.")
    assert len(high) == len(low) == 400
    for names in (high, low):
        stripped = sorted(P.strip_expert(n) for n in names)
        assert hashlib.sha256("\n".join(stripped).encode()).hexdigest() == LIGHTNING_MODULES_SHA256
        comfy = {f"blocks.{i}.{w}" for i in range(40) for w in COMFY_BLOCK0_WEIGHTS}
        assert set(stripped) <= comfy
    # and the exported keys are ComfyUI's LoRA keys of those modules (a tiny pair: the same names at block scale)
    pair = tiny_pair()
    injected = inject(pair)
    for expert_name, sub in P.split_adapter(injected).items():
        keys = lora_mod.export_state_dict(sub, fmt="comfy")
        assert all(k.startswith("diffusion_model.blocks.") for k in keys)
        assert {k.rsplit(".", 2)[0] if k.endswith(".weight") else k.rsplit(".", 1)[0] for k in keys} == \
            {"diffusion_model." + n for n in sub}


OPTIMIZERS = ["adamw", "adamw8bit", "adafactor", "muon", "normuon", "automagic3", "automagic4", "keel", "keel3"]


@pytest.mark.parametrize("opt_name", OPTIMIZERS)
def test_idle_expert_untouched_by_the_optimizer(opt_name):
    """After steps on the high expert alone, every low.* adapter tensor and its optimizer state are bit-identical,
    with no restore: the idle expert takes no gradient, its param groups are its own (pair_param_groups), the
    ceiling reset leaves gradless groups alone. Then the low expert trains and moves."""
    from rulztrainer.trainer import build_optimizer, build_scheduler, pair_param_groups, reset_lr_at_ceiling
    from rulztrainer.config import trained_optimizer

    if opt_name == "adamw8bit":
        bnb = pytest.importorskip("bitsandbytes")
        try:
            t = torch.nn.Parameter(torch.zeros(4096))
            t.grad = torch.ones(4096)
            bnb.optim.AdamW8bit([t]).step()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"bitsandbytes AdamW8bit does not run on this CPU: {e}")
    # (automagic_max_lr = learning_rate: the adapted lr starts on its ceiling, so the ceiling reset fires)
    cfg = TrainConfig(optimizer=opt_name, learning_rate=1e-3, weight_decay=0.1, automagic_lr_reset=True,
                      automagic_max_lr=1e-3, automagic_min_lr=1e-5)
    pair = tiny_pair()
    injected = inject(pair)
    name, lr, _ = trained_optimizer(cfg)
    groups = pair_param_groups(injected, cfg, name, lr)
    assert {g["name"].split(".")[0] for g in groups} == {"high", "low"}
    opt = build_optimizer(cfg, groups, pairs=lora_mod.lora_pairs(injected))
    sched = build_scheduler(cfg, opt)
    low = [p for n, m in injected.items() if n.startswith("low.") for p in m.adapter_params().values()]
    high = [p for n, m in injected.items() if n.startswith("high.") for p in m.adapter_params().values()]

    def snapshot(params):
        def clone(v):
            if isinstance(v, torch.Tensor):
                return v.detach().clone()
            if isinstance(v, dict):
                return {k: clone(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return type(v)(clone(x) for x in v)
            return v
        return [(p.detach().clone(), clone(opt.state.get(p, {}))) for p in params]

    def same(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool(
                (a == b).all() or (torch.isnan(a) & torch.isnan(b)).all())
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b

    def train(expert, n):
        pair.set_active(expert)
        gen = torch.Generator().manual_seed(5)
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            sigma = P.expert_sigmas(2, gen, expert, pair.boundary)
            x = torch.randn(2, 4, 4, 4, generator=gen)
            out = pair(x.to(torch.bfloat16), sigma * 1000.0, torch.randn(2, 8, 32, generator=gen))
            out.float().pow(2).mean().backward()
            torch.nn.utils.clip_grad_norm_(list(lora_mod.lora_parameters(injected)), 1.0)
            opt.step()
            if hasattr(opt, "get_avg_learning_rate"):  # (the trainer passes the idle expert's parameters)
                reset_lr_at_ceiling(opt, 1e-4, idle={id(p) for p in (low if expert == "high" else high)})
            sched.step()

    train("low", 2)  # the low expert has state of its own before it goes idle
    idle = snapshot(low)
    trained = snapshot(high)
    train("high", 6)
    # Automagic 4 and Keel keep ONE sensitivity reference for the whole optimizer (a quantile over every tensor that
    # had a gradient in the step) and copy it into each parameter's state as "sens_ref" so a resume restores it: that
    # copy follows the optimizer-wide value, which the training expert's steps move. Everything that is the idle
    # expert's own (its weights, adapted lr, sign history, moments, step counts) must be bit-identical.
    shared = {"sens_ref"} if hasattr(opt, "_ref") else set()
    for (w, st), p in zip(idle, low):
        assert torch.equal(w, p.detach()), "an idle low.* weight moved"
        now = opt.state.get(p, {})
        assert same({k: v for k, v in st.items() if k not in shared},
                    {k: v for k, v in now.items() if k not in shared}), "an idle low.* optimizer state changed"
        if "sens_ref" in shared and "sens_ref" in now:
            assert torch.equal(now["sens_ref"].float(), opt._ref.float().to(now["sens_ref"].device))
    assert any(not torch.equal(w, p.detach()) for (w, _), p in zip(trained, high)), "the high expert did not train"
    if hasattr(opt, "get_avg_learning_rate"):  # the training expert's ceiling reset still fires (it reads no .grad)
        assert all(float(opt.state[p]["lr"]) < 1e-3 for p in high if "lr" in opt.state.get(p, {}))
        assert any("lr" in opt.state.get(p, {}) for p in high)
    moved = snapshot(low)
    train("low", 2)
    assert any(not torch.equal(w, p.detach()) for (w, _), p in zip(moved, low)), "the low expert did not train"
