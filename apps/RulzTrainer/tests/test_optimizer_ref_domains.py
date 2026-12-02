"""Automagic 4's (and Keel's) sensitivity reference per reference domain (a param group's "ref_domain"; Wan 2.2
A14B's two experts): every other run trains bit-identically to before, each domain measures and keeps its own
reference, a domain's first step only measures, and the domains survive a resume from a state without them."""
import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rulztrainer.optimizers.automagic4 import Automagic4
from rulztrainer.optimizers.keel import Keel

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_automagic4_golden", HERE / "fixtures" / "make_automagic4_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def _same(a, b, path="") -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert torch.equal(a, b), f"{path} differs"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"{path}: keys {sorted(map(str, a))} vs {sorted(map(str, b))}"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


RTOL, ATOL = 1e-5, 1e-7  # the golden's tolerance on another torch build or OS


def _close(a, b, path="") -> None:
    """_same, with floating-point values within RTOL / ATOL; integers, bools, step counters, sign histories exact."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        if a.is_floating_point():
            assert torch.allclose(a.float(), b.float(), rtol=RTOL, atol=ATOL), f"{path} differs beyond the tolerance"
        else:
            assert torch.equal(a, b), f"{path} differs"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and not isinstance(a, bool):
        assert isinstance(b, float) and math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL), f"{path}: {a!r} vs {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("kind", golden.KINDS)
def test_golden_unchanged(kind):
    """The fixed problem against the fixture made by the pre-change optimizers (4.27.0, a3d6d1b9: params, optimizer
    state, brake_stats, lrs), with no ref_domain and with the same ref_domain on every group.

    Every bit when this torch version and OS are the fixture's ("meta"). On another build or OS (CI's ubuntu job with
    the latest CPU torch) log / exp / matmul may differ in the last bit, so there floating-point values are compared
    within rtol 1e-5 / atol 1e-7, and integers, bools, step counters and sign histories exactly. The two runs here
    (no domain, one domain on every group) are always compared with each other exactly: same process, same build."""
    fixture = torch.load(golden.FIXTURE, weights_only=True)
    plain, domain = golden.run(kind), golden.run(kind, "expert")
    _same(plain, domain, f"{kind} no domain vs one domain")
    exact = fixture["meta"] == golden.meta()
    (_same if exact else _close)(fixture[kind], plain, kind)


def test_golden_tolerance_compare():
    """The other-environment comparison passes the fixture against itself within the tolerance and refuses a float
    moved beyond it, an integer moved at all, and a changed sign history."""
    want = torch.load(golden.FIXTURE, weights_only=True)["automagic4"]
    _close(want, copy.deepcopy(want))
    near = copy.deepcopy(want)
    near["params"]["a0"] = near["params"]["a0"] * (1 + 1e-7)
    _close(want, near)
    for bad in ("far", "step", "hist"):
        b = copy.deepcopy(want)
        if bad == "far":
            b["params"]["a0"] = b["params"]["a0"] * (1 + 1e-3)
        elif bad == "step":
            b["state"][0]["step"] += 1
        else:
            b["state"][0]["sign_history"] = b["state"][0]["sign_history"] ^ 1
        with pytest.raises(AssertionError):
            _close(want, b)


def test_a_domain_that_measured_nothing_alive_is_not_the_brake_reference():
    """A domain whose first step had only all-zero gradients gets no reference; brake_stats' top-level reference stays
    the domain that last stepped with one (C), not the first in group order (A)."""
    ps = _params()
    ps.update({"c" + k[1:]: v for k, v in _params(seed=1).items() if k.startswith("a")})
    opt = _make("automagic4", [{"params": _of(ps, d), "ref_domain": d} for d in "ABC"])
    for s in range(2):
        _step("automagic4", opt, ps, "A", s)
    for s in range(2):
        _step("automagic4", opt, ps, "C", s)
    opt.zero_grad(set_to_none=True)
    for p in _of(ps, "B"):
        p.grad = torch.zeros_like(p)
    opt.step()
    assert "B" not in opt._refs and all(opt.state[p]["step"] == 1 for p in _of(ps, "B"))
    assert opt.brake_stats()["reference"] == float(opt._refs["C"])


def test_a_domain_whose_state_was_replaced_away_measures_first():
    """State replaced from outside (a race's follow_leader clears and refills opt.state) so that a domain has none
    while another has some: that domain's stale reference goes and its next step only measures. With no state at
    all, an inherited reference stays (inherit_reference)."""
    ps = _params()
    opt = _two("automagic4", ps)
    for d in "AB":
        for s in range(2):
            _step("automagic4", opt, ps, d, s)
    assert set(opt._refs) == {"A", "B"}
    for p in _of(ps, "B"):
        del opt.state[p]
    opt.get_learning_rates()  # (any refresh)
    assert set(opt._refs) == {"A"}
    b_before = [p.detach().clone() for p in _of(ps, "B")]
    _step("automagic4", opt, ps, "B", 5)
    assert all(torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B"))), "B stepped on a stale reference"
    nxt = _two("automagic4", _clone(ps))
    nxt.inherit_reference(opt)
    nxt.get_learning_rates()
    assert set(nxt._refs) == {"A", "B"}


def test_brake_stats_refreshes_the_references_first():
    """A relay copies another optimizer's state in: brake_stats reads the references from the new mirrors."""
    ps = _params()
    src = _two("automagic4", ps)
    for s in range(2):
        _step("automagic4", src, ps, "A", s)
    dst = _two("automagic4", ps)
    for p in _of(ps, "A"):
        dst.state[p] = copy.deepcopy(src.state[p])
    assert dst._refs == {}  # (nothing has refreshed yet)
    st = dst.brake_stats()
    assert st is not None and st["reference"] == float(src._refs["A"])


def test_the_carry_copies_the_references():
    from rulztrainer.trainer import optimizer_carry

    ps = _params()
    opt = _two("automagic4", ps)
    for s in range(2):
        _step("automagic4", opt, ps, "A", s)
    carry = optimizer_carry(opt)
    kept = carry._refs["A"].clone()
    for s in range(2, 5):
        _step("automagic4", opt, ps, "A", s)
    assert not torch.equal(opt._refs["A"], kept)
    assert torch.equal(carry._refs["A"], kept), "the carry followed the live mirrors"


def test_release_optimizer_drops_domains_and_references():
    from rulztrainer.trainer import optimizer_carry, release_optimizer

    ps = _params()
    opt = _two("keel", ps)
    _step("keel", opt, ps, "A", 0)
    carry = optimizer_carry(opt)
    release_optimizer(opt)
    assert opt._param_domain == {} and opt._refs == {} and not opt.state
    assert set(carry._refs) == {"A"}  # (the carry's own copy)


# ---------------------------------------------------------------- two domains on a small problem

KW = dict(lr=1e-3, min_lr=1e-5, max_lr=1e-2, weight_decay=0.01, polarity_history=4, bucket_elems=256, fused=False)


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.nn.Parameter(torch.randn(*s, generator=g) * 0.1)
            for n, s in (("a1", (8, 8)), ("a2", (8,)), ("a3", (32, 16)), ("b1", (8, 8)), ("b2", (8,)), ("b3", (16, 8)))}


def _clone(ps):
    return {k: torch.nn.Parameter(p.detach().clone()) for k, p in ps.items()}


def _of(ps, d):
    return [ps[k] for k in ps if k.startswith(d.lower())]


def _make(kind, groups, **extra):
    return (Keel(groups, **KW, **extra) if kind == "keel" else Automagic4(groups, **KW, **extra))


def _two(kind, ps, domains=("A", "B"), **extra):
    """A by_type-like split: two groups per domain."""
    groups = []
    for d in domains:
        mine = _of(ps, d)
        groups += [{"params": mine[:2], "ref_domain": d}, {"params": mine[2:], "ref_domain": d}]
    return _make(kind, groups, **extra)


def _alone(kind, ps, d, **extra):
    mine = _of(ps, d)
    return _make(kind, [{"params": mine[:2]}, {"params": mine[2:]}], **extra)


def _step(kind, opt, ps, d, step):
    """One optimizer step on domain d's params (two micro-batches; the other domain gets no gradient)."""
    opt.zero_grad(set_to_none=True)
    for m in range(2):
        g = torch.Generator().manual_seed(100 * step + m + (0 if d == "A" else 50))
        if kind == "keel":
            opt.observe(torch.tensor([0.3 + 0.4 * m]))
        loss = torch.zeros(())
        for i, p in enumerate(_of(ps, d)):
            w = p if p.dim() == 2 else p.unsqueeze(0)
            x = torch.randn(4, w.shape[1], generator=g)
            t = torch.randn(4, w.shape[0], generator=g)
            loss = loss + (i + 1.0) * ((x @ w.T) - t).pow(2).mean()
        loss.backward()
    opt.step()


def _snap(opt, params):
    return [(p.detach().clone(), copy.deepcopy(opt.state.get(p, {}))) for p in params]


def _snap_same(a, b, what):
    for i, ((w0, s0), (w1, s1)) in enumerate(zip(a, b)):
        assert torch.equal(w0, w1), f"{what}: weight {i} moved"
        _same(s0, s1, f"{what}: state {i}")


@pytest.mark.parametrize("kind", ["automagic4", "keel"])
def test_each_domain_measures_first_and_trains_as_if_alone(kind):
    """A trains 5 steps, then B: B's first step only measures (weights, sign history and lr unchanged; step 1), its
    reference comes from B's tensors alone, A's weights and state (sens_ref included) stay bit-identical through B's
    steps, and each domain ends exactly where an optimizer holding only that domain's params does."""
    ps = _params()
    pa, pb = _clone(ps), _clone(ps)
    opt, oa, ob = _two(kind, ps), _alone(kind, pa, "A"), _alone(kind, pb, "B")
    for s in range(5):
        _step(kind, opt, ps, "A", s)
        _step(kind, oa, pa, "A", s)
    assert set(opt._refs) == {"A"} and opt._ref is None
    _snap_same(_snap(oa, _of(pa, "A")), _snap(opt, _of(ps, "A")), "A vs A alone")
    assert not any(opt.state.get(p) for p in _of(ps, "B"))
    a_before = _snap(opt, _of(ps, "A"))
    b_before = [p.detach().clone() for p in _of(ps, "B")]
    lrs_before = opt.get_learning_rates()
    _step(kind, opt, ps, "B", 0)
    assert all(torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B"))), "B's measuring step moved B"
    for p in _of(ps, "B"):
        st = opt.state[p]
        assert st["step"] == 1 and st["hist_fill"] == 0 and torch.equal(st["sens_ref"], opt._refs["B"])
    start = float(torch.tensor(1e-3, dtype=torch.float32))
    assert opt.get_learning_rates()[:2] == lrs_before[:2] and opt.get_learning_rates()[2:] == [start, start]
    _snap_same(a_before, _snap(opt, _of(ps, "A")), "A during B's first step")
    _step(kind, ob, pb, "B", 0)
    assert torch.equal(opt._refs["B"], ob._ref)
    for s in range(1, 7):
        _step(kind, opt, ps, "B", s)
        _step(kind, ob, pb, "B", s)
        _snap_same(a_before, _snap(opt, _of(ps, "A")), f"A during B's step {s}")
    assert any(not torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B"))), "B did not train"
    _snap_same(_snap(ob, _of(pb, "B")), _snap(opt, _of(ps, "B")), "B vs B alone")
    assert torch.equal(opt._refs["A"], oa._ref) and torch.equal(opt._refs["B"], ob._ref)
    assert not torch.equal(opt._refs["A"], opt._refs["B"])
    for d in "AB":
        assert all(torch.equal(opt.state[p]["sens_ref"], opt._refs[d]) for p in _of(ps, d))
    # back to A: A carries on from its own reference (no new measuring step), as A alone would
    _step(kind, opt, ps, "A", 5)
    _step(kind, oa, pa, "A", 5)
    _snap_same(_snap(oa, _of(pa, "A")), _snap(opt, _of(ps, "A")), "A after B")


def test_keel_lookahead_state_before_a_domains_first_step_still_measures():
    """The lookahead's anchor makes state (step 0, no reference) for every param, the idle domain's too: that
    domain's first step still only measures."""
    ps = _params()
    opt = _two("keel", ps, lookahead=True)
    for s in range(3):
        _step("keel", opt, ps, "A", s)
    assert opt.on_probe(50.0, 1.0) == "anchor"
    for p in _of(ps, "B"):
        st = opt.state[p]
        assert st["step"] == 0 and "sens_ref" not in st and "anchor" in st
    assert "B" not in opt._refs
    b_before = [p.detach().clone() for p in _of(ps, "B")]
    _step("keel", opt, ps, "B", 0)
    assert all(torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B")))
    assert all(opt.state[p]["step"] == 1 and opt.state[p]["hist_fill"] == 0 for p in _of(ps, "B"))
    _step("keel", opt, ps, "B", 1)
    assert any(not torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B")))


def _strip(sd):
    sd = copy.deepcopy(sd)
    for g in sd["param_groups"]:
        g.pop("ref_domain", None)
    return sd


@pytest.mark.parametrize("kind", ["automagic4", "keel"])
def test_domains_survive_a_resume_from_a_state_without_them(kind):
    """A state saved with no ref_domain in its groups (4.27.0's): the constructor's domains are put back, A's
    reference is restored, B (no state yet) still measures first, and B's steps leave A's mirrors alone. Same when
    the saved groups name other domains."""
    ps0 = _params()
    first = _two(kind, ps0)
    for s in range(4):
        _step(kind, first, ps0, "A", s)
    ref_a = first._refs["A"].clone()
    saved = copy.deepcopy(first.state_dict())
    assert [g.get("ref_domain") for g in saved["param_groups"]] == ["A", "A", "B", "B"]
    swapped = copy.deepcopy(saved)
    for g in swapped["param_groups"]:
        g["ref_domain"] = "B" if g["ref_domain"] == "A" else "A"
    for sd in (_strip(saved), swapped):
        ps = _clone(ps0)
        opt = _two(kind, ps)
        opt.load_state_dict(copy.deepcopy(sd))
        assert [g.get("ref_domain") for g in opt.param_groups] == ["A", "A", "B", "B"]
        assert set(opt._refs) == {"A"} and torch.equal(opt._refs["A"], ref_a) and opt._ref is None
        a_before = _snap(opt, _of(ps, "A"))
        b_before = [p.detach().clone() for p in _of(ps, "B")]
        _step(kind, opt, ps, "B", 0)
        assert all(torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B"))), "B trained on A's reference"
        _step(kind, opt, ps, "B", 1)
        _snap_same(a_before, _snap(opt, _of(ps, "A")), "A during B after the resume")
        assert not torch.equal(opt._refs["B"], ref_a)


@pytest.mark.parametrize("kind", ["automagic4", "keel"])
def test_resume_from_one_shared_reference(kind):
    """A 4.27.0-style A14B state, where both experts' params carry the one shared reference: each domain starts from
    it, and from then on only a domain's own steps move its reference and mirrors."""
    ps = _params()
    old = _make(kind, [{"params": _of(ps, "A")}, {"params": _of(ps, "B")}])  # no domains: one shared reference
    for s in range(3):
        _step(kind, old, ps, "A", s)
        _step(kind, old, ps, "B", s)
    shared = old._ref.clone()
    assert all(torch.equal(old.state[p]["sens_ref"], shared) for p in ps.values())
    sd = _strip(old.state_dict())
    for h in old._hook_handles:
        h.remove()
    opt = _make(kind, [{"params": _of(ps, "A"), "ref_domain": "A"}, {"params": _of(ps, "B"), "ref_domain": "B"}])
    opt.load_state_dict(sd)
    assert torch.equal(opt._refs["A"], shared) and torch.equal(opt._refs["B"], shared) and opt._ref is None
    b_before = _snap(opt, _of(ps, "B"))
    _step(kind, opt, ps, "A", 3)
    _snap_same(b_before, _snap(opt, _of(ps, "B")), "B during A's step")
    assert not torch.equal(opt._refs["A"], shared) and torch.equal(opt._refs["B"], shared)


def test_inherit_reference_and_the_fine_tune_carry_take_every_domain():
    from rulztrainer.trainer import optimizer_carry

    ps = _params()
    opt = _two("automagic4", ps)
    _step("automagic4", opt, ps, "A", 0)
    _step("automagic4", opt, ps, "B", 0)
    nxt = _two("automagic4", _clone(ps))
    nxt.inherit_reference(opt)
    assert set(nxt._refs) == {"A", "B"} and all(torch.equal(nxt._refs[d], opt._refs[d]) for d in "AB")
    carry = optimizer_carry(opt)
    assert not hasattr(carry, "_ref") and set(carry._refs) == {"A", "B"}
    nxt = _two("automagic4", _clone(ps))
    nxt.inherit_reference(carry)
    assert all(torch.equal(nxt._refs[d], opt._refs[d]) for d in "AB")
    # the old carry shape (only _ref) and a default-domain optimizer: as before
    plain = _alone("automagic4", _clone(ps), "A")
    plain.inherit_reference(SimpleNamespace(_ref=opt._refs["A"]))
    assert torch.equal(plain._ref, opt._refs["A"]) and set(plain._refs) == {None}
    c = optimizer_carry(plain)
    assert torch.equal(c._ref, plain._ref) and set(c._refs) == {None}
    # an optimizer with state takes nothing
    nxt = _two("automagic4", ps)
    _step("automagic4", nxt, ps, "A", 0)
    before = dict(nxt._refs)
    nxt.inherit_reference(carry)
    assert nxt._refs == before


def test_brake_stats_with_named_domains():
    """No default domain: brake_stats is None until some domain has a reference, then its top-level reference is
    the domain that stepped last; each group's is its own domain's."""
    ps = _params()
    opt = _two("automagic4", ps)
    assert opt.brake_stats() is None
    _step("automagic4", opt, ps, "A", 0)
    _step("automagic4", opt, ps, "A", 1)
    st = opt.brake_stats()
    assert st["reference"] == float(opt._refs["A"])
    assert [g["reference"] for g in st["groups"]] == [float(opt._refs["A"])] * 2 + [None, None]
    _step("automagic4", opt, ps, "B", 0)
    _step("automagic4", opt, ps, "B", 1)
    st = opt.brake_stats()
    assert st["reference"] == float(opt._refs["B"])
    assert [g["reference"] for g in st["groups"]] == [float(opt._refs["A"])] * 2 + [float(opt._refs["B"])] * 2
    _step("automagic4", opt, ps, "A", 2)
    assert opt.brake_stats()["reference"] == float(opt._refs["A"])


def test_add_param_group_keeps_domains_and_references():
    ps = _params()
    opt = _make("automagic4", [{"params": _of(ps, "A"), "ref_domain": "A"}])
    _step("automagic4", opt, ps, "A", 0)
    ref_a = opt._refs["A"]
    opt.add_param_group({"params": _of(ps, "B"), "ref_domain": "B"})
    assert opt._group_domain == ["A", "B"] and torch.equal(opt._refs["A"], ref_a) and "B" not in opt._refs
    b_before = [p.detach().clone() for p in _of(ps, "B")]
    _step("automagic4", opt, ps, "B", 0)
    assert all(torch.equal(w, p.detach()) for w, p in zip(b_before, _of(ps, "B")))


# ---------------------------------------------------------------- Wan 2.2 A14B's groups


def test_a14b_pair_groups_keep_one_reference_per_expert():
    """pair_param_groups' groups (ref_domain = the expert) straight into Keel, several expert switches: each expert's
    params carry their own expert's reference, the idle expert's state is bit-identical through the other's steps,
    and the two references differ."""
    from rulztrainer import lora as lora_mod
    from rulztrainer.archs import Wan22Arch
    from rulztrainer.config import TrainConfig, trained_optimizer
    from rulztrainer.trainer import pair_param_groups
    from rulztrainer.wan22 import pair as P
    from rulztrainer.wan22.model import Wan22Transformer

    tiny = dict(patch_size=(1, 2, 2), in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=16,
                num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32, cross_attn_norm=True, eps=1e-6)
    torch.manual_seed(0)
    pair = P.WanExpertPair(Wan22Transformer(**tiny), Wan22Transformer(**tiny), 0.875, "cpu")
    names = [e + "." + n for e in ("high", "low") for n in
             Wan22Arch().lora_module_names(pair.expert(e), ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"], None)]
    injected = lora_mod.inject_lora(pair, 4, 4.0, [], names=names)
    with torch.no_grad():
        for m in injected.values():
            m.lora_up.weight.normal_(0, 0.01)
    pair.home_adapters()
    cfg = TrainConfig(optimizer="keel", learning_rate=1e-3)
    name, lr, _ = trained_optimizer(cfg)
    groups = pair_param_groups(injected, cfg, name, lr)
    assert {g["ref_domain"] for g in groups} == {"high", "low"}
    assert all(g["ref_domain"] == g["name"].split(".")[0] for g in groups)
    other = pair_param_groups(injected, TrainConfig(optimizer="adamw"), "adamw", 1e-3)
    assert not any("ref_domain" in g for g in other)  # (the other optimizers' groups are as before)
    opt = Keel([{"params": g["params"], "ref_domain": g["ref_domain"]} for g in groups],
               pairs=lora_mod.lora_pairs(injected), lr=1e-3, min_lr=1e-5, max_lr=1e-2, fused=False)
    of = {e: [p for n, m in injected.items() if n.startswith(e + ".") for p in m.adapter_params().values()]
          for e in ("high", "low")}
    gen = torch.Generator().manual_seed(5)

    def train(expert, n):
        pair.set_active(expert)
        for _ in range(n):
            idle = "low" if expert == "high" else "high"
            before = _snap(opt, of[idle])
            opt.zero_grad(set_to_none=True)
            sigma = P.expert_sigmas(2, gen, expert, pair.boundary)
            opt.observe(sigma)
            x = torch.randn(2, 4, 4, 4, generator=gen)
            out = pair(x.to(torch.bfloat16), sigma * 1000.0, torch.randn(2, 8, 32, generator=gen))
            out.float().pow(2).mean().backward()
            opt.step()
            _snap_same(before, _snap(opt, of[idle]), f"idle {idle} while {expert} trains")

    for expert, n in (("low", 2), ("high", 3), ("low", 2), ("high", 2), ("low", 1)):
        train(expert, n)
    assert set(opt._refs) == {"high", "low"} and opt._ref is None
    for e in ("high", "low"):
        assert all(torch.equal(opt.state[p]["sens_ref"], opt._refs[e]) for p in of[e])
    assert not torch.equal(opt._refs["high"], opt._refs["low"])
