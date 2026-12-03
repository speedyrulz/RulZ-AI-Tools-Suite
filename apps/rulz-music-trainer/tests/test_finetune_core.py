"""M10 core: the full fine-tune controller (common/finetune.py), its config section and the loop's fine-tune path.

Tiny CPU models only. Covers the design's test list items 1-5: discovery over two roots, window packing (forced
2+ windows), oversized layers, accumulation never split, the anchor, optimizer replacement with the global lr
schedule going on, fp32 / bf16 / int8 QuantLinear round trips without compounding, delta files (round trip and
strict rejection), active and partial stop saves, and SVD extraction (exact at full rank, rank caps).
"""
from __future__ import annotations

import json
import weakref

import fakes
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulzmusic.common import finetune as F
from rulzmusic.common import quant as Q
from rulzmusic.core.config import FINETUNE_LOOP_DEFAULTS, FinetuneConfig, LoopConfig
from rulzmusic.core.loop import FineTuneRun, finetune_optimizer, lr_at, train

ID = F.DeltaIdentity("fakefamily", "tiny", "sha256:base-fp32")


# ---------------------------------------------------------------- tiny models
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return x + torch.tanh(self.k(self.q(self.norm(x))))


class Trunk(nn.Module):
    def __init__(self, d=8, n=3):
        super().__init__()
        self.layers = nn.ModuleList(Block(d) for _ in range(n))
        self.head = nn.Linear(d, 4)

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return self.head(x)


def two_roots(seed=0, d=8, n=3, dtype=torch.float32):
    torch.manual_seed(seed)
    trunk = Trunk(d, n).to(dtype)
    cond = nn.ModuleDict({"proj": nn.Linear(3, 5), "norm": nn.LayerNorm(5)}).to(dtype)
    return {"trunk": trunk, "cond": cond}


def trunk_slots(n=3, head=True, cond=True):
    out = [("trunk", f"layers.{i}.{p}") for i in range(n) for p in ("q", "k")]
    if head:
        out.append(("trunk", "head"))
    if cond:
        out.append(("cond", "proj"))
    return out


def snapshot(roots):
    return {f"{r}.{k}": v.detach().clone() for r, m in roots.items() for k, v in m.state_dict().items()}


class TwoRootStage(fakes.FakeFlowStage):
    """The fake flow stage with a trunk and a conditioning root; records the active window of every micro-batch."""

    def __init__(self):
        super().__init__(channels=4, cond_dim=3)
        self.ctl = None
        self.trace: list = []

    def load_trainable(self, cfg):
        torch.manual_seed(0)
        return {"net": nn.Sequential(nn.Linear(4 + 1 + 5, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(),
                                     nn.Linear(16, 4)),
                "cond": nn.ModuleDict({"proj": nn.Linear(3, 5), "norm": nn.LayerNorm(5)})}

    def predict(self, nets, batch, x_t, t):
        if self.ctl is not None and torch.is_grad_enabled():
            self.trace.append(self.ctl.active)
        b, n, _ = x_t.shape
        c = nets["cond"]["norm"](nets["cond"]["proj"](batch["cond"]))
        extra = torch.cat([t.view(b, 1, 1).expand(b, n, 1), c.unsqueeze(1).expand(b, n, -1)], dim=-1)
        return nets["net"](torch.cat([x_t, extra], dim=-1))


STAGE_SLOTS = [("net", "0"), ("net", "2"), ("net", "4"), ("cond", "proj")]


def stage_run(tmp_path=None, budget_weights=None, anchor=0.0, ft_steps=3, int8=False, **cfg_kw):
    stage = TwoRootStage()
    nets = stage.load_trainable(None)
    if int8:  # the middle trunk layer as the app's int8 QuantLinear (fp32 compute on the CPU)
        lin = nets["net"][2]
        nets["net"][2] = Q.QuantLinear(Q.quantize_weight(lin.weight.detach(), "int8"), lin.bias.detach(),
                                       torch.float32)
    ctl = F.FineTuneController(nets, STAGE_SLOTS, identity=ID, anchor=anchor)
    bpw = F.bytes_per_weight("adafactor", anchored=anchor > 0)
    budget = (budget_weights or 10**9) * bpw
    ctl.plan(budget, bpw)
    stage.ctl = ctl
    base = dict(steps=12, lr=1e-3, batch_size=2, grad_accum=2, seed=4, lr_scheduler="cosine", warmup_steps=2,
                timestep_mode="uniform", output_dir=str(tmp_path) if tmp_path else None)
    base.update(cfg_kw)
    return stage, nets, ctl, LoopConfig(**base), ft_steps


# ---------------------------------------------------------------- 1. discovery
def test_discovery_two_roots_freezes_everything():
    roots = two_roots()
    ctl = F.FineTuneController(roots, trunk_slots(), identity=ID)
    assert list(ctl.slots) == [F.slot_key(r, n) for r, n in trunk_slots()]
    assert ctl.slot_ids() == trunk_slots()
    assert all(not p.requires_grad for m in roots.values() for p in m.parameters())  # biases, norms, all
    s = ctl.slots["trunk:layers.1.q"]
    assert (s.comp, s.block, s.shape, s.fmt) == ("trunk:layers.*.q", 1, (8, 8), "dense")
    assert ctl.slots["cond:proj"].comp == "cond:proj" and ctl.slots["trunk:head"].block is None
    assert ctl.n_params == 6 * 64 + 32 + 15 and ctl.largest_layer_numel == 64


@pytest.mark.parametrize("bad, msg", [
    ([("trunk", "head"), ("trunk", "head")], "listed twice"),
    ([("nope", "head")], "unknown root"),
    ([("trunk", "layers.9.q")], "no such module"),
    ([("trunk", "layers.0.norm")], "cannot fine-tune a LayerNorm"),
    ([], "no target layers"),
])
def test_discovery_refusals(bad, msg):
    with pytest.raises(F.FineTuneError, match=msg):
        F.FineTuneController(two_roots(), bad, identity=ID)


def test_same_layer_reached_twice_and_parametrized_layers_are_refused():
    roots = two_roots()
    roots["cond"].alias = roots["trunk"].head
    with pytest.raises(F.FineTuneError, match="same layer"):
        F.FineTuneController(roots, [("trunk", "head"), ("cond", "alias")], identity=ID)
    roots = two_roots()

    class Scale(nn.Module):
        def forward(self, w):
            return w * 2

    torch.nn.utils.parametrize.register_parametrization(roots["trunk"].head, "weight", Scale())
    with pytest.raises(F.FineTuneError, match="parametrization"):
        F.FineTuneController(roots, [("trunk", "head")], identity=ID)
    with pytest.raises(F.FineTuneError, match="root id"):
        F.FineTuneController({"a:b": nn.Linear(2, 2)}, [("a:b", "")], identity=ID)


def test_component_keys():
    assert F.component_key("layers.7.attn.q_proj") == ("layers.*.attn.q_proj", 7)
    assert F.component_key("0") == ("*", 0) and F.component_key("head") == ("head", None)
    assert F.describe_window(["trunk:layers.0.q", "trunk:layers.1.q", "trunk:layers.3.q", "cond:proj"]) == \
        "trunk:layers.*.q blocks 0-3 (3); cond:proj"


# ---------------------------------------------------------------- 2. windows and budget
def test_window_packing_is_deterministic_and_visits_every_slot_once():
    ctl = F.FineTuneController(two_roots(), trunk_slots(), identity=ID)
    one = ctl.plan(10**9, 12)  # everything fits: one window, components in model order
    assert len(one) == 1 and one[0][:3] == ["trunk:layers.0.q", "trunk:layers.1.q", "trunk:layers.2.q"]
    assert sorted(one[0]) == sorted(ctl.slots)
    windows = ctl.plan(150 * 12, 12)  # 150 weights per window: each q/k component (3 x 64) is cut by blocks
    assert len(windows) >= 2
    flat = [k for w in windows for k in w]
    assert sorted(flat) == sorted(ctl.slots) and len(flat) == len(set(flat))
    assert all(ctl.window_params(i) * 12 <= 150 * 12 for i in range(len(windows)))
    assert windows == F.FineTuneController(two_roots(), trunk_slots(), identity=ID).plan(150 * 12, 12)
    assert windows[0] == ["trunk:layers.0.q", "trunk:layers.1.q"]  # model order, blocks in order


def test_oversized_layer_and_budget_helper():
    ctl = F.FineTuneController(two_roots(), trunk_slots(), identity=ID)
    with pytest.raises(F.FineTuneError, match="alone needs"):
        ctl.plan(63 * 12, 12)
    assert F.bytes_per_weight("adafactor") == 12 and F.bytes_per_weight("adamw") == 20
    assert F.bytes_per_weight("adafactor", anchored=False) == 10
    with pytest.raises(F.FineTuneError, match="unknown fine-tune optimizer"):
        F.bytes_per_weight("sgd")
    gib = 2**30
    assert F.window_budget(10 * gib, reserve_bytes=4 * gib, largest_layer_numel=1000, bytes_per_weight=12) == 6 * gib
    assert F.window_budget(10 * gib, reserve_bytes=0, largest_layer_numel=1000, bytes_per_weight=12,
                           window_gb=1.5) == int(1.5 * gib)
    with pytest.raises(F.FineTuneError, match="measured reserve"):
        F.window_budget(10 * gib, reserve_bytes=0, largest_layer_numel=1000, bytes_per_weight=12)
    with pytest.raises(F.FineTuneError, match="no GPU memory is left"):
        F.window_budget(2 * gib, reserve_bytes=3 * gib, largest_layer_numel=1000, bytes_per_weight=12)
    with pytest.raises(F.FineTuneError, match="largest target layer alone needs"):
        F.window_budget(gib, reserve_bytes=gib // 2, largest_layer_numel=gib // 12, bytes_per_weight=12)


# ---------------------------------------------------------------- 3. the loop: windows, accumulation, lr, anchor
def test_loop_forced_two_windows(tmp_path):
    stage, nets, ctl, cfg, ft_steps = stage_run(tmp_path, budget_weights=300)
    assert len(ctl.windows) >= 2
    start = snapshot(nets)
    windows_seen, lrs = [], []
    run = FineTuneRun(ctl, window_steps=ft_steps, on_window=lambda s, i, opt: windows_seen.append((s, i, opt)))
    res = train(stage, stage.make_items(), cfg, nets=nets, finetune=run, on_step=lambda s, loss, lr: lrs.append(lr))
    assert len(res.losses) == 12 and res.step == 12 and not res.checkpoints
    # every micro-batch of a step saw one window (2 per step), and windows change only every ft_steps steps
    per_step = [stage.trace[i:i + cfg.grad_accum] for i in range(0, len(stage.trace), cfg.grad_accum)]
    assert len(per_step) == 12 and all(len(set(s)) == 1 for s in per_step)
    n = len(ctl.windows)
    assert [s[0] for s in per_step] == [(i // ft_steps) % n for i in range(12)]
    # a fresh optimizer per window, the schedule global
    assert [(s, i) for s, i, _ in windows_seen] == [(k * ft_steps, k % n) for k in range(12 // ft_steps)]
    assert len({id(o) for _, _, o in windows_seen}) == len(windows_seen)
    assert type(windows_seen[0][2]).__name__ == "Adafactor"
    assert lrs == [lr_at(cfg, s) for s in range(12)]
    # no checkpoint folder; the final delta written; the nets hold original + delta in their own layers
    assert not list(tmp_path.glob("checkpoint-*"))
    assert [p.name for p in tmp_path.glob("finetune-delta*")] == ["finetune-delta.safetensors"]
    assert F.read_delta_metadata(tmp_path / "finetune-delta.safetensors")["step"] == "12"
    assert ctl.active is None and not any(isinstance(m, F.TunedLinear) for net in nets.values() for m in net.modules())
    end = snapshot(nets)
    trained = {f"{s.root}.{s.name}.weight" for s in ctl.slots.values()}
    for key, before in start.items():
        if key in trained:
            continue
        assert torch.equal(before, end[key]), key  # biases, norms and the rest: bit-equal
    for s in ctl.slots.values():
        expect = ctl.base_weight(s) + (s.delta.float() if s.delta is not None else 0)
        assert torch.equal(end[f"{s.root}.{s.name}.weight"], expect.to(s.dtype))
        assert s.delta is not None  # every window trained
    assert all(not p.requires_grad for net in nets.values() for p in net.parameters())


def test_loop_refusals(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run()
    run = FineTuneRun(ctl, window_steps=3)
    with pytest.raises(ValueError, match="resume_from"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=run, resume_from=tmp_path)
    with pytest.raises(ValueError, match="optimizer_factory"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=run,
              optimizer_factory=lambda p, lr: torch.optim.SGD(p, lr))
    with pytest.raises(ValueError, match="needs `nets`"):
        train(stage, stage.make_items(), cfg, finetune=run)
    nets["cond"]["norm"].weight.requires_grad_(True)  # something else would train too
    with pytest.raises(ValueError, match="outside the fine-tune"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=run)
    assert ctl.active is None  # written back after the refusal
    with pytest.raises(ValueError, match="resume_from"):
        FinetuneConfig(enabled=True).check_run(resume_from="x")
    FinetuneConfig(enabled=False).check_run(resume_from="x")


def test_single_window_never_rotates_and_saves_when_asked(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(tmp_path, save_every=4, steps=10)
    assert len(ctl.windows) == 1
    seen = []
    run = FineTuneRun(ctl, window_steps=1, on_window=lambda s, i, o: seen.append(s), on_save=lambda i: None)
    res = train(stage, stage.make_items(), cfg, nets=nets, finetune=run)
    assert seen == [0] and set(stage.trace) == {0}
    assert [(s.step, s.final, s.partial, s.requested_step) for s in res.finetune_saves] == \
        [(4, False, False, 4), (8, False, False, 8), (10, True, False, None)]
    assert all(s.delta_path is not None and s.delta_path.is_file() for s in res.finetune_saves)


def test_anchor_after_each_step_with_that_steps_lr():
    stage, nets, ctl, cfg, ft_steps = stage_run(budget_weights=300, anchor=0.05)
    rates, real = [], ctl.pull_to_base

    def spy(rate):
        rates.append(rate)
        real(rate)
    ctl.pull_to_base = spy
    train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=ft_steps))
    assert rates == [lr_at(cfg, s) * 0.05 for s in range(12)]


def test_pull_to_base_is_exact():
    roots = two_roots()
    ctl = F.FineTuneController(roots, trunk_slots(), identity=ID, anchor=0.1)
    ctl.plan(10**9, 12)
    ctl.activate(0)
    s = ctl.slots["trunk:head"]
    base = ctl.base_weight(s)
    with torch.no_grad():
        s.live.weight.add_(torch.ones_like(s.live.weight))
    w = s.live.weight.detach().clone()
    ctl.pull_to_base(0.25)
    assert torch.equal(s.live.weight.detach(), w - (w - base) * 0.25)
    untouched = ctl.slots["trunk:layers.0.q"]
    assert torch.equal(untouched.live.weight.detach(), ctl.base_weight(untouched))  # stays where it is
    ctl.deactivate()


# ---------------------------------------------------------------- 4. round trips without compounding
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_round_trip_without_compounding(dtype):
    roots = two_roots(dtype=dtype)
    orig = snapshot(roots)
    bias = roots["trunk"].layers[0].q.bias
    ctl = F.FineTuneController(roots, trunk_slots(), identity=ID)
    ctl.plan(10**9, 12)
    for _ in range(3):  # untrained: the original, exactly
        ctl.activate(0)
        ctl.deactivate()
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in orig.items())
    ctl.activate(0)
    s = ctl.slots["trunk:layers.0.q"]
    assert s.live.weight.dtype == torch.float32 and s.live.bias is not None
    assert Q.linear_compute_dtype(s.live) == dtype  # the trunk's compute dtype, not the fp32 master weight's
    with torch.no_grad():
        s.live.weight.add_(0.01)
    ctl.deactivate()
    after = roots["trunk"].layers[0].q
    assert type(after) is nn.Linear and after.weight.dtype == dtype and after.bias is bias  # the same bias tensor
    expect = (ctl.base_weight(s) + s.delta.float()).to(dtype)
    for _ in range(3):  # repeated swaps rebuild from the original + delta: no drift
        assert torch.equal(roots["trunk"].layers[0].q.weight, expect)
        ctl.activate(0)
        assert torch.equal(s.live.weight.detach(), ctl.base_weight(s) + s.delta.float())
        ctl.deactivate()
    assert roots["trunk"].layers[0].q.weight.device == s.device


def _int8_roots():
    torch.manual_seed(1)
    trunk = Trunk(16, 2)
    for i in range(2):
        lin = trunk.layers[i].q
        ql = Q.QuantLinear(Q.quantize_weight(lin.weight.detach(), "int8"), lin.bias.detach(), torch.float32)
        ql.int8_matmul = True  # a flag that must come back on re-quantization
        trunk.layers[i].q = ql
    return {"trunk": trunk}


def test_int8_quantlinear_round_trip_without_compounding():
    roots = _int8_roots()
    ql = roots["trunk"].layers[0].q
    q0, s0, bias0 = ql.qdata.clone(), ql.scale.clone(), ql.bias
    slots = [("trunk", "layers.0.q"), ("trunk", "layers.1.q"), ("trunk", "layers.0.k")]
    ctl = F.FineTuneController(roots, slots, identity=ID)
    assert ctl.slots["trunk:layers.0.q"].fmt == "int8" and ctl.slots["trunk:layers.0.k"].fmt == "dense"
    ctl.plan(10**9, 12)
    ctl.activate(0)
    ctl.deactivate()
    back = roots["trunk"].layers[0].q
    assert isinstance(back, Q.QuantLinear) and torch.equal(back.qdata, q0) and torch.equal(back.scale, s0)
    ctl.activate(0)
    s = ctl.slots["trunk:layers.0.q"]
    deq = Q.QuantWeight("int8", q0, s0, None, (16, 16)).dequantize(torch.float32)
    assert torch.equal(s.live.weight.detach(), deq)
    assert Q.linear_compute_dtype(s.live) == torch.float32 == s.dtype
    with torch.no_grad():
        s.live.weight.add_(torch.linspace(-0.05, 0.05, 256).view(16, 16))
    ctl.deactivate()
    expect = Q.quantize_weight(deq + s.delta.float(), "int8")
    for _ in range(3):  # always re-quantized from the original + delta, never from the last re-quantization
        cur = roots["trunk"].layers[0].q
        assert torch.equal(cur.qdata, expect.qdata) and torch.equal(cur.scale, expect.scale)
        assert cur.int8_matmul is True and cur.bias is bias0 and cur.compute_dtype == torch.float32
        ctl.activate(0)
        assert torch.equal(s.live.weight.detach(), deq + s.delta.float())
        ctl.deactivate()
    assert ctl.slots["trunk:layers.1.q"].delta is None  # untouched: original bytes
    assert torch.equal(ctl.slots["trunk:layers.1.q"].base.qdata, roots["trunk"].layers[1].q.qdata)


# ---------------------------------------------------------------- 5. delta files
def _trained_controller(roots=None, steps=True):
    roots = roots or two_roots()
    ctl = F.FineTuneController(roots, trunk_slots(), identity=ID)
    ctl.plan(150 * 12, 12)
    ctl.activate(0)
    with torch.no_grad():
        for k in ctl.windows[0]:
            ctl.slots[k].live.weight.add_(0.02)
    if steps:
        ctl.record_step()
    return ctl, roots


def test_delta_round_trip_and_continuation(tmp_path):
    ctl, roots = _trained_controller()
    path = ctl.save_delta(tmp_path / "d.safetensors", metadata={"note": "hi", "step": 1})  # live window included
    ctl.deactivate()
    df = F.load_delta_file(path)
    assert df.identity == ID and df.metadata == {"note": "hi", "step": "1"}
    assert set(df.deltas) == {F.split_key(k) for k in ctl.windows[0]}
    assert df.progress["complete"] is False and df.progress["slot_steps"]["trunk:layers.0.q"] == 1
    fresh = two_roots()
    ctl2 = F.FineTuneController(fresh, trunk_slots(), identity=ID)
    assert ctl2.load_delta(path) == len(ctl.windows[0])
    for k, s in ctl.slots.items():
        a, b = s.delta, ctl2.slots[k].delta
        assert (a is None and b is None) or torch.equal(a, b)
    assert snapshot(fresh).keys() == snapshot(roots).keys()
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in snapshot(fresh).items())
    assert not ctl2.coverage_even and ctl2.progress()["continued_from"] == str(path)  # still partial
    with pytest.raises(F.FineTuneError, match="reserved"):
        ctl2.save_delta(tmp_path / "x.safetensors", metadata={"targets": "x"})


@pytest.mark.parametrize("change, msg", [
    ("family", "family"), ("variant", "variant"), ("fingerprint", "base_fingerprint"),
    ("shape", "shape or format differs"), ("missing", "missing from the file"), ("extra", "does not have"),
])
def test_delta_strict_rejection(tmp_path, change, msg):
    ctl, _ = _trained_controller()
    path = ctl.save_delta(tmp_path / "d.safetensors")
    ident, slots, roots = ID, trunk_slots(), two_roots()
    if change == "family":
        ident = F.DeltaIdentity("other", ID.variant, ID.base_fingerprint)
    elif change == "variant":
        ident = F.DeltaIdentity(ID.family, "xl", ID.base_fingerprint)
    elif change == "fingerprint":
        ident = F.DeltaIdentity(ID.family, ID.variant, "sha256:base-int8")
    elif change == "shape":
        roots = two_roots(d=6)
    elif change == "missing":  # this run has a target the file does not list
        roots["trunk"].extra = nn.Linear(2, 2)
        slots = trunk_slots() + [("trunk", "extra")]
    elif change == "extra":
        slots = trunk_slots(cond=False)
    other = F.FineTuneController(roots, slots, identity=ident)
    before = snapshot(roots)
    with pytest.raises(F.FineTuneError, match=msg):
        other.load_delta(path)
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in before.items())  # nothing changed


def test_delta_file_validation(tmp_path):
    plain = tmp_path / "plain.safetensors"
    save_file({"a": torch.zeros(2)}, str(plain))
    with pytest.raises(F.FineTuneError, match="not a RulZ Music Trainer"):
        F.load_delta_file(plain)
    with pytest.raises(F.FineTuneError, match="no such"):
        F.load_delta_file(tmp_path / "missing.safetensors")
    ctl, _ = _trained_controller()
    path = ctl.save_delta(tmp_path / "d.safetensors")
    tensors = load_file(str(path))
    meta = F.read_delta_metadata(path)
    for edit, msg in ((("format_version", "3"), None), (None, "not in the file's target list"),
                      ("shape", "has shape")):
        t2, m2 = dict(tensors), dict(meta)
        if edit == ("format_version", "3"):
            m2["format_version"] = "3"
            msg = "format version"
        elif edit is None:
            t2["trunk:nothere.delta"] = torch.zeros(2, 2, dtype=torch.bfloat16)
        else:
            k = next(iter(t2))
            t2[k] = torch.zeros(3, 3, dtype=torch.bfloat16)
        bad = tmp_path / "bad.safetensors"
        save_file(t2, str(bad), metadata=m2)
        with pytest.raises(F.FineTuneError, match=msg):
            F.load_delta_file(bad)
    ctl.deactivate()
    ctl.activate(0)
    with pytest.raises(RuntimeError, match="before any window"):
        ctl.load_delta(path)
    ctl.deactivate()


def test_int8_slot_through_the_loop(tmp_path):
    stage, nets, ctl, cfg, ft_steps = stage_run(tmp_path, budget_weights=300, int8=True)
    s = ctl.slots["net:2"]
    q0 = s.base.qdata.clone()
    assert s.fmt == "int8" and len(ctl.windows) >= 2
    train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=ft_steps))
    cur = nets["net"][2]
    assert isinstance(cur, Q.QuantLinear) and s.delta is not None and torch.equal(s.base.qdata, q0)
    expect = Q.quantize_weight(ctl.base_weight(s) + s.delta.float(), "int8")
    assert torch.equal(cur.qdata, expect.qdata) and torch.equal(cur.scale, expect.scale)


def test_stop_on_a_save_step_saves_once(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(tmp_path, save_every=2)
    got = []
    res = train(stage, stage.make_items(), cfg, nets=nets, should_stop=lambda: True,
                finetune=FineTuneRun(ctl, window_steps=3, on_save=got.append))
    assert res.step == 1 and [(i.step, i.final, i.stopped) for i in got] == [(1, True, True)]
    stage, nets, ctl, cfg, _ = stage_run(tmp_path, save_every=2)
    n = {"k": 0}

    def stop():
        n["k"] += 1
        return n["k"] == 4
    got = []
    train(stage, stage.make_items(), cfg, nets=nets, should_stop=stop,
          finetune=FineTuneRun(ctl, window_steps=3, on_save=got.append))
    assert [(i.step, i.final, i.requested_step) for i in got] == [(2, False, 2), (4, True, 4)]


def test_reserved_delta_metadata_is_refused_before_training(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(tmp_path)
    steps = []
    with pytest.raises(ValueError, match="reserved"):
        train(stage, stage.make_items(), cfg, nets=nets, on_step=lambda s, loss, lr: steps.append(s),
              finetune=FineTuneRun(ctl, delta_metadata={"family": "x"}))
    assert steps == [] and ctl.active is None


def test_stop_saves_the_active_window_labelled_partial(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(tmp_path, budget_weights=300)
    n = {"k": 0}

    def stop():
        n["k"] += 1
        return n["k"] >= 3
    got = []
    run = FineTuneRun(ctl, window_steps=5, on_save=got.append, delta_metadata={"family_note": "x"})
    res = train(stage, stage.make_items(), cfg, nets=nets, finetune=run, should_stop=stop)
    assert res.stopped and res.step == 3 and got == res.finetune_saves
    info = got[-1]
    assert (info.step, info.final, info.stopped, info.partial) == (3, True, True, True)
    df = F.load_delta_file(info.delta_path)
    assert {F.slot_key(*k) for k in df.deltas} == set(ctl.windows[0])  # the live window's weights were saved
    assert df.metadata["partial"] == "true" and df.metadata["family_note"] == "x"
    assert ctl.active is None


def test_periodic_saves_wait_for_the_cycle_end(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(tmp_path, budget_weights=480, steps=20, save_every=3)
    n = len(ctl.windows)
    assert n == 2  # 4 steps per window: cycles end at 8, 16
    res = train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=4))
    assert [(s.step, s.requested_step, s.partial, s.final) for s in res.finetune_saves] == \
        [(8, 3, False, False), (16, 9, False, False), (20, 18, True, True)]


def test_save_callback_leaves_training_rng_alone(tmp_path):
    def run(with_extract):
        stage, nets, ctl, cfg, _ = stage_run(budget_weights=300, steps=8, save_every=2, caption_dropout=0.0)
        hook = (lambda info: ctl.extract([2])) if with_extract else None
        # a randomized draw inside the callback must not change what follows
        cb = (lambda info: (torch.rand(5), hook and hook(info))) if with_extract else None
        return train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=2,
                                                                                    on_save=cb)).losses
    assert run(True) == run(False)


# ---------------------------------------------------------------- 6. extraction
def test_svd_extraction_exact_at_full_rank_and_capped():
    torch.manual_seed(3)
    d = torch.randn(6, 10)
    f = F.extract_factors({("r", "a"): d}, [64, 2, 6])
    full = f[64][("r", "a")]
    assert full.rank == 6 and full.alpha == 6.0 and full.down.shape == (6, 10) and full.up.shape == (6, 6)
    assert torch.allclose(full.up @ full.down, d, atol=1e-5)
    two = f[2][("r", "a")]
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    assert torch.allclose(two.up @ two.down, (u[:, :2] * s[:2]) @ vh[:2], atol=1e-5)
    assert two.rank == 2 and two.alpha == 2.0 and torch.equal(f[6][("r", "a")].down, full.down)
    assert F.extract_factors({("r", "z"): torch.zeros(4, 4)}, [4]) == {4: {}}  # untouched layers left out
    with pytest.raises(F.FineTuneError):
        F.extract_factors({}, [4, 4])
    with pytest.raises(F.FineTuneError):
        F.extract_factors({}, [0])


def test_randomized_svd_is_seeded_and_keeps_the_global_rng():
    torch.manual_seed(5)
    d = torch.randn(600, 40) @ torch.randn(40, 700)
    state = torch.get_rng_state()
    a = F.lowrank_factors(d, 8)
    b = F.lowrank_factors(d, 8)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[0].shape == (8, 700)


def test_extract_from_controller_and_from_file_agree(tmp_path):
    ctl, _ = _trained_controller()
    ctl.deactivate()  # deltas now bf16, as in the file
    path = ctl.save_delta(tmp_path / "d.safetensors")
    live = ctl.extract([4, 64])
    df, filed = F.extract_delta_file(path, [4, 64])
    assert set(live[4]) == set(filed[4]) == {F.split_key(k) for k in ctl.windows[0]}
    for k, fac in live[64].items():
        assert torch.allclose(fac.up @ fac.down, filed[64][k].up @ filed[64][k].down, atol=1e-5)
        assert fac.rank == min(64, *ctl.slots[F.slot_key(*k)].shape)
    empty = F.FineTuneController(two_roots(), trunk_slots(), identity=ID)
    empty.plan(10**9, 12)
    p2 = empty.save_delta(tmp_path / "e.safetensors")
    with pytest.raises(F.FineTuneError, match="nothing to extract"):
        F.extract_delta_file(p2, [4])


# ---------------------------------------------------------------- 7. config and optimizer
def test_finetune_config_defaults_and_validation():
    c = FinetuneConfig()
    assert (c.enabled, c.window_gb, c.window_steps, c.extract_ranks, c.save_delta, c.resume, c.anchor,
            c.optimizer) == (False, 0.0, 100, [64], True, "", 0.01, "adafactor")
    assert FINETUNE_LOOP_DEFAULTS == {"lr": 1e-5}
    assert FinetuneConfig.from_dict({"enabled": True, "extract_ranks": [32, 64], "window_steps": 25}).window_steps == 25
    for bad in ({"window_steps": 24}, {"extract_ranks": [64, 64]}, {"extract_ranks": []}, {"anchor": -1},
                {"window_gb": float("nan")}, {"optimizer": "sgd"}, {"enabled": "yes"}, {"extract_ranks": [0]}):
        with pytest.raises(ValueError):
            FinetuneConfig.from_dict(bad)
    with pytest.raises(ValueError, match="unknown finetune settings"):
        FinetuneConfig.from_dict({"rotate_epochs": 1})
    assert FinetuneConfig().optimizer_settings()["weight_decay"] == 0.0
    assert FinetuneConfig(optimizer="adamw").optimizer_settings() == {"name": "adamw", "weight_decay": 0.0}
    assert json.dumps(FinetuneConfig().to_dict())


def test_finetune_optimizer_and_run_from_config():
    p = [nn.Parameter(torch.zeros(3, 3))]
    opt = finetune_optimizer(p, 1e-5, FinetuneConfig().optimizer_settings())
    g = opt.param_groups[0]
    assert type(opt).__module__.startswith("transformers") and g["relative_step"] is False
    assert g["scale_parameter"] is False and g["weight_decay"] == 0.0 and g["lr"] == 1e-5
    with pytest.raises(ValueError, match="weight decay"):
        finetune_optimizer(p, 1e-5, {"name": "adamw", "weight_decay": 0.1})
    ctl = F.FineTuneController(two_roots(), trunk_slots(), identity=ID, anchor=0.01)
    run = FineTuneRun.from_config(ctl, FinetuneConfig(enabled=True, window_steps=40))
    assert run.window_steps == 40 and run.optimizer["name"] == "adafactor" and run.save_delta
    with pytest.raises(ValueError, match="anchor"):
        FineTuneRun.from_config(F.FineTuneController(two_roots(), trunk_slots(), identity=ID),
                                FinetuneConfig(enabled=True))
    with pytest.raises(ValueError, match="enabled"):
        FineTuneRun.from_config(ctl, FinetuneConfig())


# ---------------------------------------------------------------- 8. review fixes (_research/m10-review/fixes-core.md)
def _moved_controller(n_windows_trained=2):
    """A controller with several inactive slots that have a delta and an active window with live weights."""
    ctl = F.FineTuneController(two_roots(), trunk_slots(), identity=ID)
    ctl.plan(150 * 12, 12)
    assert len(ctl.windows) > n_windows_trained
    for i in range(n_windows_trained):
        ctl.activate(i)
        with torch.no_grad():
            for k in ctl.windows[i]:
                ctl.slots[k].live.weight.add_(torch.randn_like(ctl.slots[k].live.weight) * 0.05)
        ctl.record_step()
        ctl.deactivate()
    ctl.activate(n_windows_trained)
    with torch.no_grad():
        for k in ctl.windows[n_windows_trained]:
            ctl.slots[k].live.weight.add_(0.03)
    return ctl


def test_fix1_extract_holds_one_delta_at_a_time(monkeypatch):
    ctl = _moved_controller()
    expect = {}
    for s in ctl.slots.values():
        if s.delta is not None or s.live is not None:
            expect[(s.root, s.name)] = ctl.delta_of(s, "cpu")
    made, alive_at_make, svd_inputs, alive_at_svd = [], [], [], []
    real_delta, real_svd = ctl._delta_cpu, F._svd_top

    def spy_delta(slot, **kw):
        alive_at_make.append(sum(r() is not None for r in made))
        d = real_delta(slot, **kw)
        made.append(weakref.ref(d))
        return d

    def spy_svd(d, rank):
        alive_at_svd.append(sum(r() is not None for r in svd_inputs))
        svd_inputs.append(weakref.ref(d))
        return real_svd(d, rank)
    monkeypatch.setattr(ctl, "_delta_cpu", spy_delta)
    monkeypatch.setattr(F, "_svd_top", spy_svd)
    out = ctl.extract([2, 64])
    monkeypatch.undo()
    assert len(made) == len(expect) >= 3
    assert alive_at_make == [0] * len(made)  # the previous layer's delta is gone before the next is built
    assert alive_at_svd == [0] * len(svd_inputs)
    assert set(out[64]) == set(expect)
    for k, d in expect.items():  # the default extraction device is the CPU; factors there
        f = out[64][k]
        assert f.down.device.type == "cpu" and torch.allclose(f.up @ f.down, d, atol=1e-4)
    ctl.deactivate()


def test_fix2_old_window_is_released_before_the_next_comes_up(tmp_path):
    stage, nets, ctl, cfg, ft_steps = stage_run(budget_weights=300, anchor=0.05)
    assert len(ctl.windows) >= 2
    refs: list = []
    alive: list = []
    real = ctl.activate

    def spy(i):
        if refs:  # no gc.collect(): reference counting alone must free the old window (its VRAM)
            alive.append(sum(r() is not None for r in refs))
        params = real(i)
        refs[:] = [weakref.ref(p) for p in params] + [weakref.ref(ctl.slots[k].live) for k in ctl.windows[i]]
        return params
    ctl.activate = spy
    train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=ft_steps))
    assert len(alive) == 12 // ft_steps - 1 and alive == [0] * len(alive)


class _FailingStage(TwoRootStage):
    def __init__(self, fail_at):
        super().__init__()
        self.calls = 0
        self.fail_at = fail_at

    def predict(self, nets, batch, x_t, t):
        if torch.is_grad_enabled():
            self.calls += 1
            if self.calls == self.fail_at:
                raise RuntimeError("boom in the forward")
        return super().predict(nets, batch, x_t, t)


def _failing_run(tmp_path, fail_at, **kw):
    stage = _FailingStage(fail_at)
    nets = stage.load_trainable(None)
    ctl = F.FineTuneController(nets, STAGE_SLOTS, identity=ID, anchor=kw.pop("anchor", 0.0))
    bpw = F.bytes_per_weight("adafactor", anchored=False)
    ctl.plan(kw.pop("budget_weights", 300) * bpw, bpw)
    stage.ctl = ctl
    base = dict(steps=12, lr=1e-3, batch_size=2, grad_accum=2, seed=4, timestep_mode="uniform",
                output_dir=str(tmp_path) if tmp_path else None)
    base.update(kw)
    return stage, nets, ctl, LoopConfig(**base)


def test_fix3_activate_is_transactional():
    roots = two_roots()
    ctl = F.FineTuneController(roots, trunk_slots(), identity=ID, anchor=0.1)
    ctl.plan(10**9, 12)
    before = snapshot(roots)
    mods = {k: ctl._module(s) for k, s in ctl.slots.items()}
    real, n = ctl._original_on_device, {"k": 0}

    def flaky(slot):
        n["k"] += 1
        if n["k"] == 3:
            raise RuntimeError("out of memory (simulated)")
        return real(slot)
    ctl._original_on_device = flaky
    with pytest.raises(RuntimeError, match="simulated"):
        ctl.activate(0)
    assert ctl.active is None
    assert all(s.live is None and s.anchor is None for s in ctl.slots.values())
    assert all(ctl._module(s) is mods[k] for k, s in ctl.slots.items())  # the very same modules back
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in before.items())
    ctl._original_on_device = real
    ctl.activate(0)  # usable again
    ctl.deactivate()


def test_fix3_rotate_failure_leaves_a_consistent_model(tmp_path):
    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=0)
    real, calls = ctl.activate, {"k": 0}

    def flaky(i):
        calls["k"] += 1
        if calls["k"] == 2:
            raise RuntimeError("no room for the next window (simulated)")
        return real(i)
    ctl.activate = flaky
    with pytest.raises(RuntimeError, match="simulated"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3))
    assert ctl.active is None and ctl.rotations == 0
    assert not any(isinstance(m, F.TunedLinear) for net in nets.values() for m in net.modules())
    first = set(ctl.windows[0])
    assert all((s.delta is not None) == (k in first) for k, s in ctl.slots.items())
    meta = F.read_delta_metadata(tmp_path / "finetune-delta.safetensors")
    assert meta["step"] == "3" and meta["stopped"] == "true" and "simulated" in meta["error"]
    assert {F.slot_key(*k) for k in F.load_delta_file(tmp_path / "finetune-delta.safetensors").deltas} == first


def test_fix3_first_activate_failure_is_inside_the_try(tmp_path):
    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=0)
    real = ctl._original_on_device
    ctl.anchor = 0.1

    def broken(slot):
        raise RuntimeError("first window failed (simulated)")
    ctl._original_on_device = broken
    with pytest.raises(RuntimeError, match="simulated"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3))
    assert ctl.active is None and all(s.live is None for s in ctl.slots.values())
    assert not (tmp_path / "finetune-delta.safetensors").exists()  # nothing trained: nothing written over
    ctl._original_on_device = real


def test_fix4_error_saves_the_live_window_labelled(tmp_path):
    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=2 * 4 + 1)  # fails in step 5's first micro-batch
    with pytest.raises(RuntimeError, match="boom"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3))
    assert ctl.active is None
    assert not any(isinstance(m, F.TunedLinear) for net in nets.values() for m in net.modules())
    path = tmp_path / "finetune-delta.safetensors"
    meta = F.read_delta_metadata(path)
    assert (meta["step"], meta["stopped"], meta["partial"], meta["final"]) == ("4", "true", "true", "true")
    assert "RuntimeError" in meta["error"] and "boom" in meta["error"]
    df = F.load_delta_file(path)
    trained = set(ctl.windows[0]) | set(ctl.windows[1])  # window 1 was live (one step) when the error came
    assert {F.slot_key(*k) for k in df.deltas} == trained
    for k in trained:  # the live window's update was kept, not lost
        assert torch.equal(df.deltas[F.split_key(k)], ctl.slots[k].delta)
    # the caller may save again: the same contents
    again = ctl.save_delta(tmp_path / "again.safetensors")
    assert {k: torch.equal(v, F.load_delta_file(again).deltas[k]) for k, v in df.deltas.items()} == \
        {k: True for k in df.deltas}


def test_fix4_optimizer_grads_and_failed_frames_are_released_before_the_write_back(tmp_path):
    class Leaky(_FailingStage):
        def predict(self, nets, batch, x_t, t):
            if torch.is_grad_enabled() and self.calls + 1 == self.fail_at:
                activations = torch.ones(64)  # stands in for the failed forward's activations
                self.leak = weakref.ref(activations)
            return super().predict(nets, batch, x_t, t)

    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=4)  # step 2's second micro-batch: grads exist
    stage.__class__ = Leaky
    opt_ref, seen = [], []
    real = ctl.deactivate

    def spy(**kw):
        live = [s.live.weight for s in ctl.slots.values() if s.live is not None]
        seen.append((kw.get("on_device", True), opt_ref[0]() is None, stage.leak() is None,
                     bool(live) and all(p.grad is None for p in live)))
        del live
        return real(**kw)
    ctl.deactivate = spy
    run = FineTuneRun(ctl, window_steps=3, on_window=lambda s, i, opt: opt_ref.append(weakref.ref(opt)))
    with pytest.raises(RuntimeError, match="boom"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=run)
    assert seen == [(False, True, True, True)]  # no gc.collect(): released by reference counting alone


def test_fix4_failed_write_back_still_saves_the_live_update(tmp_path, caplog):
    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=3)  # step 2, window 0 live with one step
    real = ctl._frozen_module

    def broken(slot):
        raise RuntimeError("cannot rebuild the frozen layer (simulated)")
    ctl._frozen_module = broken
    with pytest.raises(RuntimeError, match="boom"):  # the original error, not the cleanup's
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3))
    assert "simulated" in caplog.text
    df = F.load_delta_file(tmp_path / "finetune-delta.safetensors")
    live = {k: ctl.slots[k] for k in ctl.windows[0]}
    assert all(s.live is not None for s in live.values())  # kept on its TunedLinear, nothing half-swapped
    for k, s in live.items():
        expect = (s.live.weight.detach().float() - ctl.base_weight(s, "cpu")).to(torch.bfloat16)
        assert torch.equal(df.deltas[F.split_key(k)], expect)
        assert torch.equal(s.delta, expect)
    ctl._frozen_module = real
    ctl.deactivate()
    assert ctl.active is None


def test_fix4_failed_error_save_is_logged(tmp_path, caplog, monkeypatch):
    stage, nets, ctl, cfg = _failing_run(tmp_path, fail_at=3)

    def no_disk(*a, **k):
        raise OSError("disk full (simulated)")
    monkeypatch.setattr(ctl, "save_delta", no_disk)
    with pytest.raises(RuntimeError, match="boom"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3))
    assert "disk full" in caplog.text and ctl.active is None


def test_fix5_quantlinear_rebuilt_wholly_on_the_layer_device():
    roots = _int8_roots()
    ctl = F.FineTuneController(roots, [("trunk", "layers.0.q")], identity=ID)
    s = ctl.slots["trunk:layers.0.q"]
    s.device = torch.device("meta")  # stands in for the GPU: any tensor left on the CPU shows
    s.bias = s.bias.to("meta")
    ql = ctl._frozen_module(s)
    assert {t.device.type for t in [*ql.buffers(), *ql.parameters()]} == {"meta"}


def test_fix6_finetune_optimizer_has_no_weight_decay_by_default():
    p = [nn.Parameter(torch.zeros(3, 3))]
    assert finetune_optimizer(p, 1e-5, {"name": "adamw"}).param_groups[0]["weight_decay"] == 0.0
    ada = finetune_optimizer(p, 1e-5, {"name": "adafactor", "scale_parameter": False, "relative_step": False,
                                       "warmup_init": False})
    assert ada.param_groups[0]["weight_decay"] == 0.0
    with pytest.raises(ValueError, match="weight decay"):
        finetune_optimizer(p, 1e-5, {"name": "adafactor", "weight_decay": 1e-3})


def test_fix7_devices_are_normalised(monkeypatch):
    ctl = F.FineTuneController(two_roots(), trunk_slots(), identity=ID, device="cpu:0")
    assert ctl.device == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert F.normalize_device("cuda") == torch.device("cuda", 1)
    assert F.normalize_device(torch.device("cuda", 0)) == torch.device("cuda", 0)
    assert F.normalize_device("cpu") == torch.device("cpu")


def test_fix8_empty_slot_name_is_refused():
    with pytest.raises(F.FineTuneError, match="root module itself"):
        F.FineTuneController({"lin": nn.Linear(2, 2)}, [("lin", "")], identity=ID)


def test_fix9_svd_restores_every_cuda_rng_for_a_cpu_tensor(monkeypatch):
    torch.manual_seed(5)
    d = torch.randn(600, 40) @ torch.randn(40, 700)
    set_calls, seeded = [], []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["state0", "state1"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: set_calls.append(list(states)))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: seeded.append(seed))
    cpu = torch.get_rng_state()
    F.lowrank_factors(d, 8)
    assert torch.equal(torch.get_rng_state(), cpu)
    assert seeded and set_calls == [["state0", "state1"]]  # every CUDA generator put back, not only the tensor's


def _rewrite_meta(path, out, **changes):
    meta = F.read_delta_metadata(path)
    for k, v in changes.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    save_file(load_file(str(path)), str(out), metadata=meta)
    return out


@pytest.mark.parametrize("progress", [
    "[]", '{"slot_steps": []}', '{"slot_steps": {"trunk:head": -1}}', '{"slot_steps": {"trunk:head": "3"}}',
    '{"slot_steps": {"trunk:head": true}}', '{"slot_steps": {"trunk:head": 1.5}}',
    '{"slot_steps": {"trunk:nothere": 1}}',
])
def test_fix10_damaged_progress_is_refused_before_any_change(tmp_path, progress):
    ctl, _ = _trained_controller()
    path = ctl.save_delta(tmp_path / "d.safetensors")
    bad = _rewrite_meta(path, tmp_path / "bad.safetensors", progress=progress)
    roots = two_roots()
    other = F.FineTuneController(roots, trunk_slots(), identity=ID)
    before = snapshot(roots)
    with pytest.raises(F.FineTuneError, match="progress"):
        other.load_delta(bad)
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in before.items())
    assert all(s.delta is None and s.steps == 0 for s in other.slots.values()) and other.continued_from is None


def test_fix11_empty_resume_from_means_none(tmp_path):
    stage, nets, ctl, cfg, _ = stage_run(steps=2)
    res = train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3), resume_from="")
    assert res.step == 2
    for blank in (None, "", "   "):
        FinetuneConfig(enabled=True).check_run(resume_from=blank)
    with pytest.raises(ValueError, match="resume_from"):
        FinetuneConfig(enabled=True).check_run(resume_from="ckpt")
    stage, nets, ctl, cfg, _ = stage_run(steps=2)
    with pytest.raises(ValueError, match="resume_from"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=3),
              resume_from="ckpt")


def test_fix12_targets_fingerprint_guards_the_original_weights(tmp_path):
    ctl, _ = _trained_controller()
    path = ctl.save_delta(tmp_path / "d.safetensors")
    meta = F.read_delta_metadata(path)
    assert meta["format_version"] == "2" and meta["targets_fingerprint"] == ctl.targets_fingerprint
    assert F.load_delta_file(path).targets_fingerprint == ctl.targets_fingerprint
    assert "targets_fingerprint" not in F.load_delta_file(path).metadata
    same = F.FineTuneController(two_roots(), trunk_slots(), identity=ID)
    assert same.targets_fingerprint == ctl.targets_fingerprint
    roots = two_roots()
    with torch.no_grad():
        roots["trunk"].layers[2].k.weight[0, 0] += 1e-3  # same shapes, same identity strings, other weights
    other = F.FineTuneController(roots, trunk_slots(), identity=ID)
    assert other.targets_fingerprint != ctl.targets_fingerprint
    before = snapshot(roots)
    with pytest.raises(F.FineTuneError, match="targets_fingerprint"):
        other.load_delta(path)
    assert all(torch.equal(v, snapshot(roots)[k]) for k, v in before.items())
    # an int8 slot: its quantized bytes and scales count
    a = F.FineTuneController(_int8_roots(), [("trunk", "layers.0.q")], identity=ID).targets_fingerprint
    r = _int8_roots()
    r["trunk"].layers[0].q.scale.mul_(1.001)
    assert F.FineTuneController(r, [("trunk", "layers.0.q")], identity=ID).targets_fingerprint != a
    # files without one, or of format version 1, are refused clearly
    for name, change, msg in (("v1", {"format_version": "1"}, "format version 1"),
                              ("nofp", {"targets_fingerprint": None}, "targets_fingerprint")):
        bad = _rewrite_meta(path, tmp_path / f"{name}.safetensors", **change)
        with pytest.raises(F.FineTuneError, match=msg):
            F.load_delta_file(bad)
