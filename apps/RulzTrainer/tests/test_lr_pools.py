"""The separate learning rates a self-tuning optimizer adapts (Automagic 5's vote pools, one rate per param group
otherwise): their names, the history the Monitor charts, the switch for one rate (automagic_depth_rates), and what the
pages and a rented instance's status show of them."""
import logging
import sys
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import LearningRateReader, RateHistory, build_optimizer, shown_rates  # noqa: E402


def _cfg(**kw):
    return TrainConfig(**{"optimizer": "keel5", "learning_rate": 1e-4, "steps": 100, "automagic_depth_rates": True, **kw})


def _lora(n=8):
    return [torch.nn.Parameter(torch.randn(*s) * 0.02) for _ in range(n) for s in ((4, 32), (32, 4))]


def _set(opt, rates):
    """Give each pool of `opt` its rate (after a step, so every tensor has state)."""
    for p in (p for g in opt.param_groups for p in g["params"]):
        p.grad = torch.randn_like(p)
    opt.step()
    for (_, ps, _, _), lr in zip(opt._pools, rates):
        for p in ps:
            opt.state[p]["lr"].fill_(lr)


@pytest.mark.parametrize("name", ["automagic5", "keel5", "keel5_fb"])
def test_a_loras_two_rates_are_named_by_their_layers(name):
    opt = build_optimizer(_cfg(optimizer=name), _lora())
    rates = opt.pool_rates()
    assert [r["label"] for r in rates] == ["layers 0-88%", "layers 88-100%"]
    assert [r["share"] for r in rates] == [0.875, 0.125]
    _set(opt, (3e-4, 1e-4))
    assert [r["lr"] for r in opt.pool_rates()] == pytest.approx([3e-4, 1e-4])
    assert opt.get_avg_learning_rate() == pytest.approx(3e-4 * 0.875 + 1e-4 * 0.125)  # (the tile's number, as before)
    assert opt.get_learning_rates() == [opt.get_avg_learning_rate()]


def test_every_rate_comes_back_in_one_read():
    class Reads(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            Reads.n += func.overloadpacket is torch.ops.aten._local_scalar_dense
            return func(*args, **(kwargs or {}))

    opt = build_optimizer(_cfg(), _lora())
    _set(opt, (3e-4, 1e-4))
    with Reads():
        opt.pool_rates()
        opt.get_avg_learning_rate()
    assert Reads.n == 0  # (stacked and read as one list per device, not a float() per pool)


def test_the_switch_leaves_one_rate_for_every_layer():
    opt = build_optimizer(_cfg(automagic_depth_rates=False), _lora())
    assert [(r["label"], r["share"]) for r in opt.pool_rates()] == [("all layers", 1.0)]
    assert TrainConfig().automagic_depth_rates is False  # (upstream's default since 20 Dec 2026)


def test_a_resume_with_the_switch_flipped_starts_at_the_saved_rates_median():
    ps = _lora()
    two = build_optimizer(_cfg(), ps)
    _set(two, (3e-4, 1e-4))
    one = build_optimizer(_cfg(automagic_depth_rates=False), [torch.nn.Parameter(p.detach().clone()) for p in ps])
    one.load_state_dict(two.state_dict())
    assert [r["lr"] for r in one.pool_rates()] == pytest.approx([3e-4])
    back = build_optimizer(_cfg(), [torch.nn.Parameter(p.detach().clone()) for p in ps])
    back.load_state_dict(one.state_dict())
    assert [r["lr"] for r in back.pool_rates()] == pytest.approx([3e-4, 3e-4])


def test_groups_keep_their_names():
    a, b = _lora(), _lora(2)
    groups = [{"params": a, "lr": 1e-4, "name": "attn"}, {"params": b, "lr": 1e-4, "name": "text"}]
    opt = build_optimizer(_cfg(automagic_groups="by_type"), groups)
    assert [r["label"] for r in opt.pool_rates()] == [
        "attn layers 0-88%", "attn layers 88-100%", *(f"text tensor {i} of 4" for i in range(1, 5))]
    k3 = build_optimizer(_cfg(optimizer="keel3", automagic_groups="by_type"), groups)
    assert [(r["label"], r["share"]) for r in k3.pool_rates()] == [("attn", 0.8), ("text", 0.2)]
    assert T.rate_group_name("high.lora") == "high" and T.rate_group_name("low.attn") == "low attn"
    # LoRA+'s two groups are one to Automagic, every down before every up: not in layer order, so not called layers
    plus = [{"params": a[0::2], "lr": 1e-4, "name": "lora_down"}, {"params": a[1::2], "lr": 1e-4, "name": "lora_up"}]
    assert build_optimizer(_cfg(), plus).pool_rates()[0]["label"] == "tensors 0-88%"


def test_many_rates_are_shown_by_group_and_an_ordinary_optimizer_has_none():
    groups = [{"params": _lora(), "name": f"g{i}"} for i in range(5)]
    opt = build_optimizer(_cfg(automagic_groups="by_type"), groups)
    assert len(opt.pool_rates()) == 10
    _set(opt, [3e-4, 1e-4] * 5)
    rates = shown_rates(opt)
    assert [r["label"] for r in rates] == ["g0", "g1", "g2", "g3", "g4"]
    assert rates[0]["lr"] == pytest.approx(3e-4 * 0.875 + 1e-4 * 0.125) and rates[0]["share"] == pytest.approx(0.2)
    many = build_optimizer(_cfg(automagic_groups="by_type", optimizer="automagic3"),
                           [{"params": _lora(1 + i % 3), "name": f"g{i}"} for i in range(12)])
    assert len(shown_rates(many)) == T.RATE_LINES
    assert shown_rates(torch.optim.AdamW(_lora(1))) == []


def test_the_history_follows_each_configuration_and_thins_itself(monkeypatch, caplog):
    monkeypatch.setattr(T, "RATE_POINTS", 10)
    a, b = build_optimizer(_cfg(), _lora()), build_optimizer(_cfg(optimizer="automagic3"), _lora())
    h = RateHistory()
    assert h.status() == {} and h.status("a") == {}
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        for step in range(20, 421, 20):
            h.note(a, step, "a")
    rows = h.status("a")["lr_pools"]["rows"]
    assert len(rows) <= 10 and rows[0][0] == 20 and rows[-1][0] == 420
    assert [r[0] for r in rows] == sorted({r[0] for r in rows}) and all(len(r) == 3 for r in rows)
    lines = [r.getMessage() for r in caplog.records if "learning rates" in r.getMessage()]
    assert len(lines) == 4 and lines[0] == "[a] learning rates: layers 0-88% 1.00e-04, layers 88-100% 1.00e-04"
    h.note(a, 420, "a")  # the same step again: no second point
    assert [r[0] for r in h.status("a")["lr_pools"]["rows"]].count(420) == 1
    h.note(b, 20, "b")
    assert h.status("b")["lr_pools"] == {"labels": ["all layers"], "shares": [1.0], "rows": [[20, 1e-4]]}
    h.note(torch.optim.AdamW(_lora(1)), 20, "c")
    assert h.status("c") == {"lr_pools": None}  # (the status merges keys: the last configuration's rates go)


def test_the_loops_reader_keeps_a_point_per_real_read():
    class Sched:
        def get_last_lr(self):
            return [0.1]

    reader, opt = LearningRateReader(), build_optimizer(_cfg(), _lora())
    for done in range(1, 62):
        reader.read(opt, Sched(), done, at=1000 + done)
    assert [r[0] for r in reader.history.status()["lr_pools"]["rows"]] == [1001, 1021, 1041, 1061]
    plain = LearningRateReader()
    plain.read(torch.optim.AdamW(_lora(1)), Sched(), 1, at=1)
    assert plain.history.status() == {}


POOLS = {"labels": ["layers 0-88%", "layers 88-100%"], "shares": [0.875, 0.125],
         "rows": [[20, 1e-4, 1e-4], [40, 2.3e-4, 1.1e-4]]}


def test_the_classic_monitors_text_and_lines():
    import webui

    assert webui.working_rate_text({"lr": 2e-4, "lr_pools": POOLS}) == "layers 0-88% 2.3e-04 · 88-100% 1.1e-04"
    three = {"labels": ["attn", "mlp", "text"], "rows": [[20, 1e-4, 3e-4, 2e-4]]}
    assert webui.working_rate_text({"lr_pools": three}) == "3 rates, 1.0e-04 to 3.0e-04"
    for odd in (None, {}, [], {"labels": ["a", "b"], "rows": []}, {"labels": ["a", "b"], "rows": [[1, 2]]},
                {"labels": ["all layers"], "rows": [[20, 1e-4]]}):
        assert webui.working_rate_text({"lr_pools": odd}) == ""
    assert webui.lr_pool_series({"lr_pools": POOLS}) == [
        {"name": "layers 0-88%", "data": [[20, 1e-4], [40, 2.3e-4]]},
        {"name": "layers 88-100%", "data": [[20, 1e-4], [40, 1.1e-4]]}]
    assert webui.lr_pool_series({"lr_pools": three}) == [] and webui.lr_pool_series({}) == []


def test_a_rented_instances_status_keeps_only_well_formed_rates():
    from rulztrainer.app import remoterun

    assert remoterun.clean({"step": 40, "lr_pools": POOLS}, "job")["lr_pools"] == POOLS
    bad = {**POOLS, "rows": [[20, 1e-4], [40, "x", 1e-4], "no", [60, 1e-4, 2e-4]]}
    assert remoterun.clean({"lr_pools": bad}, "job")["lr_pools"]["rows"] == [[60, 1e-4, 2e-4]]
    for odd in ("x", None, {}, {"labels": [], "rows": []}, {"labels": ["a"], "rows": "x"}):
        assert "lr_pools" not in remoterun.clean({"step": 1, "lr_pools": odd}, "job")


@pytest.mark.parametrize("name", ["automagic5", "keel5"])
def test_a_relay_from_separate_rates_into_one_rate_trains_at_one(name):
    """follow_leader copies the winner's state tensor by tensor: the follower's own pools each get one rate again."""
    from types import SimpleNamespace

    from rulztrainer.race import follow_leader

    ps = _lora()
    two = build_optimizer(_cfg(optimizer=name), ps)
    _set(two, (3e-4, 1e-4))
    one = build_optimizer(_cfg(optimizer=name, automagic_depth_rates=False), ps)
    win = SimpleNamespace(name="a", weights={}, state={"optimizer": two}, offloaded=[])
    v = SimpleNamespace(name="b", weights={}, state={"optimizer": one}, offloaded=[])
    follow_leader(win, v)
    assert {round(float(one.state[p]["lr"]), 7) for p in ps} == {3e-4}
    assert sorted({round(float(two.state[p]["lr"]), 7) for p in ps}) == [1e-4, 3e-4]  # (the winner's are its own)


def test_a_resume_that_merges_rates_says_so(caplog):
    ps = _lora()
    two = build_optimizer(_cfg(), ps)
    _set(two, (3e-4, 1e-4))
    with caplog.at_level("INFO", logger="rulztrainer"):
        build_optimizer(_cfg(), ps).load_state_dict(two.state_dict())
        assert "go on as one" not in caplog.text
        build_optimizer(_cfg(automagic_depth_rates=False), ps).load_state_dict(two.state_dict())
    assert "go on as one" in caplog.text
