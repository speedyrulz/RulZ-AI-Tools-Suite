"""Full fine-tune (finetune.py): components and windows, swapping a window in and out of a quantized model, deltas
against the original base, extraction to a LoRA that reproduces the delta, delta files, the CLI, and the trainer's
rotation / save cadence on a tiny stand-in model (CPU)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import finetune as FT  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer, build_scheduler  # noqa: E402


class Block(nn.Module):
    def __init__(self, d, big):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.ffn = nn.Linear(d, big, bias=True)

    def forward(self, x):
        return x + self.ffn(self.q(x))[..., : x.shape[-1]]


class Tiny(nn.Module):
    def __init__(self, d=32, big=64, n=3):
        super().__init__()
        torch.manual_seed(0)
        self.text = nn.Linear(d, d)
        self.layers = nn.ModuleList(Block(d, big) for _ in range(n))

    def forward(self, x):
        x = self.text(x)
        for b in self.layers:
            x = b(x)
        return x


def _names(model):
    return [n for n, m in model.named_modules() if isinstance(m, (nn.Linear, Q.QuantLinear))]


def test_components_and_windows():
    assert FT.component_key("layers.7.proj.q") == ("layers.*.proj.q", 7)
    assert FT.component_key("text_embedder.blocks.1.qkv") == ("text_embedder.blocks.*.qkv", 1)
    assert FT.component_key("text_fusion.proj") == ("text_fusion.proj", None)
    slots = [FT.Slot(f"layers.{i}.q", "layers.*.q", i, 100, (10, 10), "bf16", None, torch.bfloat16) for i in range(4)]
    slots += [FT.Slot(f"layers.{i}.ffn", "layers.*.ffn", i, 300, (30, 10), "bf16", None, torch.bfloat16)
              for i in range(4)]
    slots += [FT.Slot("head", "head", None, 50, (5, 10), "bf16", None, torch.bfloat16)]
    # budget 1000 bytes at 1 byte per weight: q (400) fits whole; ffn (1200) is cut by blocks (3 + 1); head joins
    wins = FT.plan_windows(slots, 1000, 1)
    assert wins == [["layers.0.q", "layers.1.q", "layers.2.q", "layers.3.q"],
                    ["layers.0.ffn", "layers.1.ffn", "layers.2.ffn"], ["layers.3.ffn"], ["head"]]
    assert FT.describe_window(wins[1]) == "layers.*.ffn blocks 0-2"
    assert FT.describe_window(wins[0]) == "layers.*.q blocks 0-3"
    assert FT.describe_window(["head"]) == "head"
    # everything in one window when it all fits; a layer bigger than the budget is refused with advice
    assert len(FT.plan_windows(slots, 10**6, 1)) == 1
    with pytest.raises(ValueError, match="alone needs"):
        FT.plan_windows(slots, 200, 1)
    assert FT.plan_budget(10 * 2**30, 3.0, 0) == 7 * 2**30 and FT.plan_budget(10 * 2**30, 3.0, 2.5) == int(2.5 * 2**30)
    assert FT.default_reserve_gb(1.0) == 6.0 and FT.epoch_steps(10, 4, 1.0) == 3 and FT.epoch_steps(10, 4, 0) == 1


def _quantized_tiny():
    m = Tiny()
    Q.quantize_module_linears(m.layers, "int8", min_dim=32)  # the blocks' Linears quantized; text stays a Linear
    for n, mod in m.named_modules():
        if isinstance(mod, Q.QuantLinear):
            mod.int8_matmul = False  # the CPU path: dequantize per forward
    return m


def test_window_round_trip_and_deltas():
    model = _quantized_tiny()
    names = _names(model)
    ft = FT.FineTuner(model, names, "cpu")
    assert {s.fmt for s in ft.slots.values()} == {"int8", "bf16"}
    ft.plan(10**9, 10)
    assert len(ft.windows) == 1
    x = torch.randn(2, 32)
    with torch.no_grad():
        before = model(x)
    params = ft.activate(0)
    assert all(isinstance(FT._inner(model, n), FT.TunedLinear) for n in names) and len(params) == len(names)
    with torch.no_grad():
        same = model(x)
    assert torch.allclose(before, same, atol=1e-5)  # the fp32 window starts at the dequantized base: no change
    with torch.no_grad():
        for p in params:
            p.add_(0.01 * torch.randn_like(p))
    with torch.no_grad():
        trained = model(x)
    live_delta = ft.delta_of(ft.slots[names[0]]).clone()
    ft.deactivate()
    assert ft.cycles == 1 and all(not isinstance(FT._inner(model, n), FT.TunedLinear) for n in names)
    slot = ft.slots[names[0]]
    assert slot.delta is not None and slot.delta.dtype == torch.bfloat16
    assert torch.allclose(slot.delta.float(), live_delta, atol=2e-3)  # the delta's own bf16 precision
    with torch.no_grad():
        after = model(x)
    assert not torch.allclose(after, before, atol=1e-3)  # the trunk carries the update (re-quantized)
    assert torch.allclose(after, trained, atol=0.1)  # within re-quantization error
    # a second activation starts from base + delta, and the base is still the original
    params = ft.activate(0)
    w0 = params[0].detach()
    assert torch.allclose(w0, ft.base_weight(slot) + slot.delta.float(), atol=1e-6)
    ft.deactivate()
    assert torch.allclose(ft.slots[names[0]].delta.float(), slot.delta.float(), atol=2e-3)


def test_the_weights_decay_toward_the_original_not_zero():
    """finetune_anchor: w -= rate * (w - original), exact for an untrained weight (int8 and bf16 layers)."""
    model = _quantized_tiny()
    names = _names(model)
    ft = FT.FineTuner(model, names, "cpu")
    ft.anchored = True
    ft.plan(10**9, 10)
    params = ft.activate(0)
    assert all(ft.slots[n].anchor is not None for n in names)
    start = [p.detach().clone() for p in params]
    ft.pull_to_base(0.1)
    assert all(torch.equal(p, s) for p, s in zip(params, start))  # nothing trained yet: nothing moves
    with torch.no_grad():
        for p in params:
            p.add_(0.05 * torch.randn_like(p))
    deltas = [ft.delta_of(ft.slots[n]).clone() for n in names]
    ft.pull_to_base(0.1)
    for n, d in zip(names, deltas):
        assert torch.allclose(ft.delta_of(ft.slots[n]), 0.9 * d, atol=1e-6)  # the delta shrinks, the base stays
    ft.deactivate()
    assert all(ft.slots[n].anchor is None for n in names)  # freed with the window
    plain = FT.FineTuner(_quantized_tiny(), _names(_quantized_tiny()), "cpu")
    plain.plan(10**9, 10)
    plain.activate(0)
    assert all(s.anchor is None for s in plain.slots.values())  # finetune_anchor 0: nothing extra on the GPU
    TrainConfig(finetune=True, finetune_anchor=0.0).validate()
    with pytest.raises(ValueError, match="finetune_anchor"):
        TrainConfig(finetune_anchor=-1).validate()


def test_extraction_reproduces_the_delta(tmp_path):
    model = _quantized_tiny()
    names = _names(model)
    ft = FT.FineTuner(model, names, "cpu")
    ft.plan(10**9, 10)
    params = ft.activate(0)
    with torch.no_grad():
        u, v = torch.randn(params[0].shape[0], 2), torch.randn(2, params[0].shape[1])
        params[0].add_(u @ v * 0.05)  # a rank-2 update on the first layer only
    ft.deactivate()
    stubs = ft.extract(2)
    assert list(stubs) == [names[0]]  # untouched layers are left out
    parts = stubs[names[0]].adapter_params()
    delta = ft.slots[names[0]].delta.float()
    assert torch.allclose(parts["lora_up"] @ parts["lora_down"], delta, atol=5e-3)  # exact at rank 2
    down, up = FT.lowrank_factors(delta, 1)
    assert (up @ down - delta).norm() < delta.norm()  # rank 1: the best rank-1 approximation
    # saved as a LoRA in the trainer's own format and read back by its loader
    path = tmp_path / "x.safetensors"
    L.save_lora(stubs, path, metadata={"ss_network_dim": "2"}, fmt="comfy")
    state = __import__("safetensors.torch", fromlist=["load_file"]).load_file(str(path))
    assert f"diffusion_model.{names[0]}.lora_down.weight" in state and float(state[f"diffusion_model.{names[0]}.alpha"]) == 2.0
    # the delta file: saved, extracted by the CLI, and continued from
    dpath = tmp_path / "job_finetune.safetensors"
    ft.save_delta(dpath, {"lora_format": "comfy", "ss_network_dim": "2"})
    from rulztrainer.extract_finetune import main

    assert main([str(dpath), "--rank", "2", "4", "--device", "cpu"]) == 0
    assert (tmp_path / "job_r2.safetensors").is_file() and (tmp_path / "job_r4.safetensors").is_file()
    fresh = _quantized_tiny()
    ft2 = FT.FineTuner(fresh, names, "cpu")
    assert ft2.load_delta(dpath) == 1
    assert torch.allclose(ft2.slots[names[0]].delta.float(), delta, atol=1e-6)
    x = torch.randn(2, 32)
    with torch.no_grad():
        assert torch.allclose(fresh(x), model(x), atol=1e-5)  # the same re-quantized trunk


def test_scheduler_offset():
    cfg = TrainConfig(steps=100, warmup_steps=10, lr_scheduler="linear", learning_rate=1.0)
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(cfg, opt, offset=50)
    assert sched.get_last_lr()[0] == pytest.approx(1 - 40 / 90)  # step 50 of the run, after the warm-up


def test_finetune_validation():
    base = dict(finetune=True, learning_rate=1e-5)
    TrainConfig(**base).validate()
    with pytest.raises(ValueError, match="race"):
        TrainConfig(**base, race=True, race_configs=[{"name": "a"}, {"name": "b"}]).validate()
    with pytest.raises(ValueError, match="data parallel"):
        TrainConfig(**base, multi_gpu="data_parallel", devices="cuda:0,cuda:1").validate()
    with pytest.raises(ValueError, match="resume_from"):
        TrainConfig(**base, resume_from="x.safetensors").validate()
    with pytest.raises(ValueError, match="region_prior"):
        TrainConfig(**base, region_prior_weight=0.5).validate()
    with pytest.raises(ValueError, match="finetune_extract_ranks"):
        TrainConfig(**base, finetune_extract_ranks=[]).validate()


def test_trainer_rotation_and_save_cadence(tmp_path, monkeypatch):
    """The trainer's fine-tune helpers on a stand-in: windows rotate every N steps, saves wait for a cycle's end."""
    model = _quantized_tiny()
    names = _names(model)
    tr = Trainer.__new__(Trainer)
    tr.cfg = TrainConfig(job_name="ft", output_dir=str(tmp_path), finetune=True, optimizer="adamw", learning_rate=1e-5,
                         batch_size=1, gradient_accumulation=1, finetune_rotate_epochs=1.0, finetune_window_gb=0.0001,
                         finetune_extract_ranks=[2, 4], finetune_save_delta=True, lora_save_dtype="bf16")
    tr.job_dir = tmp_path
    tr.devices = ["cpu"]
    tr.arch = SimpleNamespace(modelspec="tiny", lora_format="comfy")
    tr.status = SimpleNamespace(update=lambda **k: None, write=lambda: None, data={"saved": []})
    tr.ft = FT.FineTuner(model, names, "cpu")
    tr.ft_rotated_at = -1
    items = [SimpleNamespace(repeats=1)] * 4  # 4 images per epoch, 1 per step: a window every 4 steps
    params, opt, sched = tr._finetune_setup(tr.cfg, items)
    n = len(tr.ft.windows)
    assert n >= 2 and tr.ft_rotate_steps == 4 and tr.ft_window == 0 and len(params) == len(tr.ft.windows[0])
    assert not tr._finetune_cycle_done(4) if n > 1 else True
    assert tr._finetune_cycle_done(4 * n) and not tr._finetune_cycle_done(4 * n - 1)
    with torch.no_grad():
        params[0].add_(0.01)
    params, opt, sched = tr._finetune_rotate(tr.cfg, 4)
    assert tr.ft_window == 1 and tr.ft.active == 1 and tr.ft_rotated_at == 4
    assert tr.ft.slots[tr.ft.windows[0][0]].delta is not None  # the first window's update is kept
    for _ in range(n - 1):
        params, opt, sched = tr._finetune_rotate(tr.cfg, 8)
    assert tr.ft.cycles == 1 and tr.ft_window == 0
    first = tr.save({}, 4 * n)
    assert first == tmp_path / f"ft_{4 * n:06d}.safetensors" and (tmp_path / f"ft_{4 * n:06d}_r4.safetensors").is_file()
    assert (tmp_path / "ft_finetune.safetensors").is_file()
    assert tr.save({}, 4 * n, final=True) == tmp_path / "ft.safetensors"


@pytest.mark.parametrize("name", ["keel", "automagic4", "automagic3", "adafactor"])
def test_a_released_optimizer_lets_its_window_go_without_gc(name):
    """A fine-tune window's optimizer must free the window's weights, gradients and state as soon as the trainer drops
    it. Keel's (and Automagic 3's) gradient hooks made a parameter -> hook -> optimizer -> parameter cycle that only a
    full garbage collection freed, so on the GPU the windows piled up and the fourth one ran out of memory."""
    import gc
    import weakref

    from rulztrainer.trainer import LearningRateReader, build_optimizer, optimizer_carry, release_optimizer

    cfg = TrainConfig(optimizer=name, learning_rate=1e-3, finetune=True, weight_decay=0.0)
    w = nn.Parameter(torch.randn(16, 16))
    opt = build_optimizer(cfg, [{"params": [w], "lr": 1e-3, "name": "finetune"}])
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        (w ** 2).sum().backward()
        opt.step()
    reader = LearningRateReader()  # the train loop's: it still names the last optimizer it read after a rotation
    reader.read(opt, SimpleNamespace(get_last_lr=lambda: [1e-3]), 1)
    carry = optimizer_carry(opt)
    if hasattr(opt, "get_avg_learning_rate"):
        assert carry.get_avg_learning_rate() == pytest.approx(float(opt.get_avg_learning_rate()))
    gone_w, gone_opt = weakref.ref(w), weakref.ref(opt)
    was = gc.isenabled()
    gc.disable()  # what matters is freeing without a collection: one ran only at random times in a run
    try:
        release_optimizer(opt)
        del opt, w
        assert gone_w() is None, "the window's weight outlived its optimizer"
        assert gone_opt() is None or not gone_opt().state
    finally:
        if was:
            gc.enable()
    nxt = build_optimizer(cfg, [{"params": [nn.Parameter(torch.zeros(4))], "lr": 1e-3, "name": "finetune"}])
    if hasattr(nxt, "inherit_reference"):
        nxt.inherit_reference(carry)  # the carry stands in for the old optimizer


@pytest.mark.parametrize("name", ["keel", "keel_fb", "automagic4", "keel3", "automagic3"])
def test_a_finetune_gets_bigger_row_slabs_and_lora_keeps_4m(name):
    """A fine-tune's Automagic 4 / Keel step works in 16M-element row slabs (fewer kernel launches); a LoRA keeps 4M.
    Keel 3 and Automagic 3 have no slabs and must still build."""
    from rulztrainer.optimizers.automagic4 import FINETUNE_BUCKET_ELEMS
    from rulztrainer.trainer import build_optimizer

    w = nn.Parameter(torch.randn(8, 8))
    ft = build_optimizer(TrainConfig(optimizer=name, learning_rate=1e-3, finetune=True, weight_decay=0.0),
                         [{"params": [w], "lr": 1e-3, "name": "finetune"}])
    lo = build_optimizer(TrainConfig(optimizer=name, learning_rate=1e-3), [nn.Parameter(torch.randn(8, 8))])
    if hasattr(lo, "bucket_elems"):
        assert ft.bucket_elems == FINETUNE_BUCKET_ELEMS == 16_000_000
        assert lo.bucket_elems == 4_000_000
    else:
        assert name in ("keel3", "automagic3")


def _replan_slots(n=8, numel=100):
    return {f"layers.{i}.q": FT.Slot(f"layers.{i}.q", "layers.*.q", i, numel, (10, 10), "bf16", None, torch.bfloat16)
            for i in range(n)}


def _flat(windows):
    return [n for w in windows for n in w]


def test_replan_fewer_windows_when_measured_is_lower():
    slots = _replan_slots()  # 800 weights; planned at 25 bytes: 2 blocks (200 weights) per window = 4 windows
    old = FT.plan_windows(list(slots.values()), 200 * 25, 25)
    assert len(old) == 4
    new, why = FT.replan_windows(slots, old, 20.0, 400 * 20)  # measured 20 bytes: 400 weights fit
    assert new is not None and "4 windows become" in why
    assert new[0] == old[0]  # window 1 stays, and first
    assert len(new) == 3 and [len(w) for w in new] == [2, 4, 2]
    assert sorted(_flat(new)) == sorted(slots) and len(_flat(new)) == len(slots)  # every slot exactly once


def test_replan_shrinks_when_measured_is_higher():
    slots = _replan_slots()
    old = FT.plan_windows(list(slots.values()), 400 * 20, 20)  # 400 weights: 2 windows of 4 blocks
    assert len(old) == 2
    new, why = FT.replan_windows(slots, old, 40.0, 250 * 40)  # measured 40 bytes: only 250 weights fit
    assert new is not None and "would not fit" in why
    assert new[0] == old[0] and all(sum(slots[n].numel for n in w) <= 250 for w in new[1:])
    assert sorted(_flat(new)) == sorted(slots)


def test_replan_keeps_the_old_plan_when_it_would_not_help():
    slots = _replan_slots()
    old = FT.plan_windows(list(slots.values()), 400 * 20, 20)
    new, why = FT.replan_windows(slots, old, 20.0, 400 * 20)  # the same cost: the same plan
    assert new is None and "fewer" in why
    new, _ = FT.replan_windows(slots, old, 25.0, 400 * 25)  # a little lower still gives two windows
    assert new is None
    assert FT.replan_windows(slots, [list(slots)], 10.0, 10**9)[0] is None  # one window: nothing to do
    assert FT.replan_windows(slots, old, 0.0, 10**6)[0] is None and FT.replan_windows(slots, old, 20.0, 0)[0] is None


def test_replan_keeps_the_old_plan_when_a_layer_does_not_fit():
    slots = _replan_slots()
    old = FT.plan_windows(list(slots.values()), 400 * 20, 20)
    new, why = FT.replan_windows(slots, old, 20.0, 50 * 20)  # 50 weights per window: one layer (100) is too big
    assert new is None and why.startswith("a layer does not fit")


def test_replan_on_a_measured_96gb_run():
    """P-H3-Image's layout on a 96 GB card, keel3 (planned 25 bytes a weight, 8 windows): at the 19.6 measured, with
    the last window gone from the card the plan drops to 6. With its fp32 weights still there (4 bytes a weight, what
    3.22.1 to 4.12.0 left at a window change) it stayed at 8, which is why releasing them matters to the re-plan."""
    comps = {"attn.qkv_proj": 5.78e9, "attn.out_proj": 1.93e9, "mlp.fc1": 7.70e9, "mlp.fc2": 3.85e9}
    slots = {}
    for comp, total in comps.items():
        for b in range(50):
            key, block = FT.component_key(f"blocks.{b}.{comp}")
            slots[f"blocks.{b}.{comp}"] = FT.Slot(f"blocks.{b}.{comp}", key, block, int(total / 50), (1, 1), "nvfp4",
                                                  None, torch.bfloat16, {})
    old = FT.plan_windows(list(slots.values()), int(73.8 * 2**30), 25)
    assert len(old) == 8
    free, total = 79.8 * 2**30, 95.0 * 2**30
    leftover = 4 * sum(slots[n].numel for n in old[0])
    new, _ = FT.replan_windows(slots, old, 19.6, int(free - 0.08 * total))
    assert len(new) == 6
    assert FT.replan_windows(slots, old, 19.6, int(free - leftover - 0.08 * total))[0] is None



def _adapter_file(tmp_path, model, names, rank=2):
    """A training adapter over every listed layer (alpha = rank): the file and each layer's change (up @ down)."""
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(5)
    state, deltas = {}, {}
    for n in names:
        lin = FT._inner(model, n)
        down = torch.randn(rank, lin.in_features, generator=gen) * 0.05
        up = torch.randn(lin.out_features, rank, generator=gen) * 0.05
        state[f"diffusion_model.{n}.lora_down.weight"], state[f"diffusion_model.{n}.lora_up.weight"] = down, up
        state[f"diffusion_model.{n}.alpha"] = torch.tensor(float(rank))
        deltas[n] = up @ down
    path = tmp_path / "adapter.safetensors"
    save_file(state, str(path))
    return path, deltas


def test_a_training_adapter_rides_on_a_finetune_and_never_enters_its_deltas(tmp_path):
    """Ideogram 4.6 keeps its training adapter in a fine-tune (as Fizgig): attached after the FineTuner, it is on for
    the training forward through the live fp32 window, off for sampling (extras on), not trainable, and the saved
    deltas and their extraction hold only the fine-tune's own update."""
    model = _quantized_tiny().requires_grad_(False)  # as a loaded model: frozen
    names = _names(model)
    ft = FT.FineTuner(model, names, "cpu")
    path, adapter = _adapter_file(tmp_path, model, names)
    assert L.attach_training_adapter(model, str(path), 1.0) == len(names)
    # the adapter's wrappers add nothing to train (only the empty slots every frozen wrapper carries)
    assert not any(p.requires_grad and p.numel() for p in model.parameters())
    x = torch.randn(2, 32)

    def with_adapter_written_in():  # the same model with each adapter change added to its weights
        ref = Tiny()
        with torch.no_grad():
            for n in names:
                ref.get_submodule(n).weight.copy_(FT._inner(model, n).weight.float()
                                                   if isinstance(FT._inner(model, n), (nn.Linear, FT.TunedLinear))
                                                   else FT._inner(model, n).qw.dequantize(torch.float32))
                ref.get_submodule(n).weight += adapter[n]
                if getattr(FT._inner(model, n), "bias", None) is not None:
                    ref.get_submodule(n).bias.copy_(FT._inner(model, n).bias.float())
        return ref(x)

    with torch.no_grad():
        L.set_extras_enabled(model, True)  # sampling: no adapter
        plain = model(x)
        L.set_extras_enabled(model, False)  # training: the adapter is on
        on = model(x)
        assert not torch.allclose(plain, on, atol=1e-4)
        assert torch.allclose(on, with_adapter_written_in(), atol=1e-4)
    ft.plan(10**9, 10)
    params = ft.activate(0)
    assert all(isinstance(model.get_submodule(n), L.LoRALinear) for n in names)  # the wrapper stays; its base swaps
    assert all(isinstance(FT._inner(model, n), FT.TunedLinear) for n in names)
    assert {id(p) for p in model.parameters() if p.requires_grad and p.numel()} == {id(p) for p in params}
    out = model(x)
    with torch.no_grad():
        assert torch.allclose(out, with_adapter_written_in(), atol=1e-4)  # the live window still sees the adapter
    out.pow(2).mean().backward()
    assert all(p.grad is not None for p in params)
    steps = {}
    with torch.no_grad():
        for n, p in zip(ft.windows[0], params):
            steps[n] = 0.01 * torch.randn_like(p)
            p.add_(steps[n])
    ft.deactivate()
    for n in names:  # the delta is the fine-tune's own step, never the adapter's change
        assert torch.allclose(ft.slots[n].delta.float(), steps[n], atol=2e-3), n
    for n, stub in ft.extract(64).items():  # the extracted LoRA (full rank here) is that step too
        parts = stub.adapter_params()
        assert torch.allclose(parts["lora_up"].float() @ parts["lora_down"].float(), steps[n], atol=3e-3), n
    with torch.no_grad():
        L.set_extras_enabled(model, True)
        sampled = model(x)
        L.set_extras_enabled(model, False)
        trained = model(x)
    assert not torch.allclose(sampled, trained, atol=1e-4)  # still switched by the extras after the swap back


@pytest.mark.parametrize("family, model_path, kept", [
    ("ideogram46", "ideogram-ai/Ideogram-4.6-dev", True), ("zimage", "Tongyi-MAI/Z-Image-Turbo", True),
    ("zimage", "Tongyi-MAI/Z-Image", False), ("qwen_image21", "Qwen/Qwen-Image-2.1", True),
    ("minimax_h3", "MiniMaxAI/MiniMax-H3", True), ("p_h3_image", "PrunaAI/P-H3-Image", True),
    ("minimax_h3_image", "MiniMaxAI/MiniMax-H3-Image", True), ("krea2", "krea/Krea-2-Raw", False)])
def test_the_trainer_keeps_the_adapter_in_a_finetune_where_fizgig_does(tmp_path, family, model_path,
                                                                                     kept):
    """Ideogram 4.6, the three H3 models, Qwen-Image 2.1 and Z-Image Turbo fine-tunes keep the training adapter (as
    Fizgig); Z-Image Base (even with a file set) and families without one (Krea 2) train without one."""
    from rulztrainer.comfy_files import planned_downloads
    from rulztrainer.config import training_adapter_in_finetune

    cfg = TrainConfig(model_path=model_path, model_arch=family, finetune=True)
    assert training_adapter_in_finetune(family, cfg) is kept
    assert ("training_adapter" in {f for f, _, _ in planned_downloads(cfg)}) is kept
    model = _quantized_tiny()
    names = _names(model)
    path, _ = _adapter_file(tmp_path, model, names)
    tr = Trainer.__new__(Trainer)
    tr.cfg = TrainConfig(model_path=model_path, model_arch=family, finetune=True, training_adapter=str(path),
                         training_adapter_strength=1.0)
    tr.arch = SimpleNamespace(name=family, label=family)
    tr.ft = FT.FineTuner(model, names, "cpu")
    tr._attach_training_adapter(model, log_it=True)
    wrapped = [n for n in names if isinstance(model.get_submodule(n), L.LoRALinear)]
    assert (len(wrapped) == len(names)) if kept else not wrapped
