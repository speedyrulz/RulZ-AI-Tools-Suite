"""Prodigy + Schedule-Free (optimizer prodigyplus, optimizers/prodigy_plus.py, vendored from prodigy-plus-schedule-free
v2.0.1): built by build_optimizer from its recipe, trains a tiny model on CPU, keeps its average apart from the weights
it steps on (schedulefree.applied: exact round trip), every save and render goes through Trainer._averaged, and what
it cannot run with is refused in validate()."""
import contextlib
import copy
import dataclasses
import inspect
import logging
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import schedulefree  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import (OPTIMIZERS, PRODIGYPLUS_DEFAULT_ARGS, PRODIGYPLUS_KEYS, SCHEDULE_FREE,  # noqa: E402
                                SELF_SETTING_RATE, TrainConfig, effective_optimizer, parse_prodigyplus_args)
from rulztrainer.optimizers.prodigy_plus import ProdigyPlusScheduleFree  # noqa: E402
from rulztrainer.runplan import optimizer_state_bytes  # noqa: E402

FAST = "d0=1e-3 use_orthograd=True eps=None"  # (a larger start than the recipe's 1e-5: a short toy run moves)


def cfg_of(**kw):
    base = dict(optimizer="prodigyplus", learning_rate=1.0, lora_ema=0.0, max_grad_norm=0.0)
    return TrainConfig(**{**base, **kw})


def toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    down = torch.nn.Parameter(torch.randn(8, 48, generator=g) * 0.1)
    up = torch.nn.Parameter(torch.zeros(48, 8))
    x = torch.randn(64, 48, generator=g)
    y = torch.randn(64, 48, generator=g)
    return down, up, x, y


def loss_of(down, up, x, y):
    return (((x @ down.T) @ up.T - y) ** 2).mean()


def run(opt, t, steps):
    down, up, x, y = t
    for _ in range(steps):
        opt.zero_grad()
        loss_of(down, up, x, y).backward()
        opt.step()


def build(t, args=FAST, **kw):
    return T.build_optimizer(cfg_of(prodigyplus_args=args, **kw), [{"params": [t[0], t[1]], "lr": 1.0, "name": "lora"}])


# ------------------------------------------------------------------------------------------------ the optimizer
def test_it_is_selectable_and_owns_its_rate():
    assert "prodigyplus" in OPTIMIZERS and "prodigyplus" in SCHEDULE_FREE and "prodigyplus" in SELF_SETTING_RATE
    assert effective_optimizer(cfg_of())[0] == "prodigyplus"
    assert optimizer_state_bytes("prodigyplus") == pytest.approx(4.4)
    cfg_of().validate()


def test_the_keys_are_the_constructors_less_the_ones_the_trainer_owns():
    params = set(inspect.signature(ProdigyPlusScheduleFree.__init__).parameters) - {"self", "params"}
    assert set(PRODIGYPLUS_KEYS) == params - {"lr", "weight_decay", "fused_back_pass"}


def test_default_args_are_fizgigs_recipe_without_bias_correction():
    """Fizgig's 908643ab took use_bias_correction out of its defaults (it held the rate at d0 for a 312-step run): the
    option stays one word away."""
    got = parse_prodigyplus_args(PRODIGYPLUS_DEFAULT_ARGS)
    assert got == {"d0": 1e-5, "use_orthograd": True, "eps": None}
    assert TrainConfig().prodigyplus_args == PRODIGYPLUS_DEFAULT_ARGS
    assert parse_prodigyplus_args(PRODIGYPLUS_DEFAULT_ARGS + " use_bias_correction=True")["use_bias_correction"] is True
    assert parse_prodigyplus_args("betas=0.9,0.95")["betas"] == (0.9, 0.95)
    opt = T.build_optimizer(cfg_of(), [torch.nn.Parameter(torch.randn(40, 40))])
    g = opt.param_groups[0]
    assert g["d0"] == 1e-5 and g["eps"] is None and g["use_orthograd"] and not g["use_bias_correction"]
    assert g["use_schedulefree"] and g["factored"] and not g["use_stableadamw"]  # atan2 turns StableAdamW off
    assert g["lr"] == 1.0 and g["weight_decay"] == 0.01  # (the Weight decay field)


def test_args_name_only_what_the_trainer_does_not_own():
    for bad, why in (("lr=0.5", "learning rate field"), ("weight_decay=0.1", "Weight decay field"),
                     ("fused_back_pass=True", "steps once"), ("nonsense=1", "not an option"),
                     ("d0", "key=value"), ("d0=fast", "not a number")):
        with pytest.raises(ValueError, match=why):
            parse_prodigyplus_args(bad)
        with pytest.raises(ValueError, match=why):
            cfg_of(prodigyplus_args=bad).validate()
    # (use_schedulefree=False would save the raw weights; betas=0,x divides by zero in eval(); beta3 and schedulefree_c
    # are the optimizer's own checks, now at validate instead of after the model has loaded)
    for bad in ("d0=0", "eps=-1", "betas=1.5,0.9", "betas=0.9", "use_schedulefree=False", "betas=0,0.99", "beta3=2",
                "schedulefree_c=-1"):
        with pytest.raises(ValueError, match="prodigyplus_args"):
            cfg_of(prodigyplus_args=bad).validate()


def test_steps_reduce_a_lora_shaped_loss_on_cpu():
    t = toy()
    opt = build(t)
    assert type(opt).__name__ == "ProdigyPlusScheduleFree" and opt.param_groups[0]["lr"] == 1.0
    before = float(loss_of(*t).detach())
    run(opt, t, 80)
    assert float(loss_of(*t).detach()) < before * 0.8
    assert opt.param_groups[0]["d"] > 1e-3  # it found a rate above its start
    assert T.current_lr(opt, None) == pytest.approx(opt.param_groups[0]["d"] * 1.0)


def test_other_parameter_shapes_step():
    """A DoRA magnitude (1-D), OFT blocks (3-D), BOFT stages (4-D) and a single number (DeLoRA's lambda) all take a step."""
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(s)) for s in ((40,), (6, 8, 8), (2, 6, 8, 8), (1,), (40, 40))]
    opt = T.build_optimizer(cfg_of(prodigyplus_args=FAST), ps)
    before = [p.detach().clone() for p in ps]
    for _ in range(3):
        for p in ps:
            p.grad = torch.randn_like(p)
        opt.step()
    assert all(not torch.equal(p, b) and torch.isfinite(p).all() for p, b in zip(ps, before))


def test_state_dict_resume_continues_identically():
    a = toy()
    opt_a = build(a)
    run(opt_a, a, 5)
    saved = copy.deepcopy(opt_a.state_dict())
    weights = [p.detach().clone() for p in a[:2]]
    run(opt_a, a, 5)
    b = toy()
    for p, w in zip(b[:2], weights):
        p.data.copy_(w)
    opt_b = build(b)
    opt_b.load_state_dict(saved)
    run(opt_b, b, 5)
    for p, q in zip(a[:2], b[:2]):
        assert torch.equal(p, q)


def test_the_schedule_is_ignored_and_the_log_shows_the_rate_it_found(caplog):
    t = toy()
    opt = build(t)
    cfg = cfg_of(lr_scheduler="cosine", warmup_steps=50)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        sched = T.build_scheduler(cfg, opt)
    assert any("schedule is ignored" in r.message for r in caplog.records)
    run(opt, t, 3)
    sched.step()
    assert opt.param_groups[0]["lr"] == 1.0


# ------------------------------------------------------------------------------------------------ the average
def stepped(steps=6):
    t = toy()
    opt = build(t)
    run(opt, t, steps)
    return t, opt


def test_saves_get_the_average_and_training_gets_its_weights_back_exactly():
    t, opt = stepped()
    params = [t[0], t[1]]
    y = [p.detach().clone() for p in params]
    beta1 = opt.param_groups[0]["betas"][0]
    assert schedulefree.is_schedule_free(opt) and not schedulefree.is_schedule_free(None)
    with schedulefree.applied(opt):
        for p, yy in zip(params, y):
            z = opt.state[p]["z"].float()
            assert torch.allclose(p, yy + (z - yy) * (1 - 1 / beta1), atol=1e-6)  # Schedule-Free's x from y and z
        assert not torch.equal(params[0], y[0])
        assert opt.param_groups[0]["train_mode"] is False
    for p, yy in zip(params, y):
        assert torch.equal(p.detach(), yy)  # exactly, not up to a lerp's rounding
    assert opt.param_groups[0]["train_mode"] is True
    for _ in range(3):  # many swaps leave nothing behind
        with schedulefree.applied(opt):
            pass
    assert all(torch.equal(p.detach(), yy) for p, yy in zip(params, y))
    run(opt, t, 1)  # still in train mode: no "Not in train mode!"


def test_training_weights_come_back_after_an_error_too():
    t, opt = stepped()
    y = t[0].detach().clone()
    with pytest.raises(RuntimeError, match="render failed"):
        with schedulefree.applied(opt):
            raise RuntimeError("render failed")
    assert torch.equal(t[0].detach(), y) and opt.param_groups[0]["train_mode"] is True


def test_the_average_before_the_first_step_is_the_weights():
    t = toy()
    opt = build(t)
    w = t[0].detach().clone()
    with schedulefree.applied(opt):  # sample_before_training: no z yet
        assert torch.equal(t[0].detach(), w)
    assert torch.equal(t[0].detach(), w)
    run(opt, t, 1)


def test_other_optimizers_are_left_alone():
    p = torch.nn.Parameter(torch.randn(8, 8))
    for opt in (torch.optim.AdamW([p]), None):
        assert not schedulefree.is_schedule_free(opt)
        with schedulefree.applied(opt):
            pass


def fake_trainer(opt, ema=None, dp=None):
    return types.SimpleNamespace(sf_optimizer=opt, _sf_applied=False, ema=ema, dp=dp)


def test_trainer_averaged_swaps_the_schedule_free_average_in_and_does_not_nest():
    t, opt = stepped()
    y = t[0].detach().clone()
    me = fake_trainer(opt)
    seen = []
    with T.Trainer._averaged(me):
        seen.append(t[0].detach().clone())
        with T.Trainer._averaged(me):  # a save inside a probe: no second swap
            seen.append(t[0].detach().clone())
        assert opt.param_groups[0]["train_mode"] is False
    assert torch.equal(seen[0], seen[1]) and not torch.equal(seen[0], y)
    assert torch.equal(t[0].detach(), y) and opt.param_groups[0]["train_mode"] is True and not me._sf_applied
    with pytest.raises(KeyError):
        with T.Trainer._averaged(me):
            raise KeyError("x")
    assert torch.equal(t[0].detach(), y) and not me._sf_applied


def test_trainer_averaged_syncs_the_data_parallel_copies_with_the_average_and_after():
    t, opt = stepped()
    calls = []
    me = fake_trainer(opt, dp=types.SimpleNamespace(sync_weights=lambda: calls.append(t[0].detach().clone())))
    with T.Trainer._averaged(me, replicas=True):
        pass
    assert len(calls) == 2 and not torch.equal(calls[0], calls[1])  # the average out to the copies, then training's
    assert torch.equal(calls[1], t[0].detach())
    with T.Trainer._averaged(me):  # (replicas not asked for)
        pass
    assert len(calls) == 2


def test_without_schedule_free_averaged_is_what_it_was():
    me = fake_trainer(None)
    with T.Trainer._averaged(me, replicas=True):
        pass
    ema_calls = []

    @contextlib.contextmanager
    def applied():
        ema_calls.append("in")
        yield
        ema_calls.append("out")

    me = fake_trainer(None, ema=types.SimpleNamespace(applied_now=False, applied=applied))
    with T.Trainer._averaged(me):
        pass
    assert ema_calls == ["in", "out"]


def test_every_save_and_render_goes_through_averaged():
    """The mid-run and final places that write the LoRA or render with it, as the source has them: each runs inside
    `_averaged` (or in a method that is only called from inside it / on a snapshot taken inside it)."""
    src = Path(T.__file__).read_text(encoding="utf-8")
    body = src[src.index("class Trainer"):]
    # save(): the checkpoints, the final file and the file saved after an error
    save = body[body.index("    def save(self, injected, step, final=False)"):]
    save = save[:save.index("    def save_state(")]
    assert "with self._averaged():\n            files = self._save_adapter(" in save
    # the holdout best, samples, the self-training render, probes (every best file is written inside _probe_finish)
    assert "with self._averaged() if averaged else contextlib.nullcontext():\n                path = self._save_adapter(" in body
    assert body.count("with self._averaged(replicas=True), lora_mod.frozen_adapters(), self._sampling_slots(") >= 2
    assert "with self._averaged(replicas=True):\n            stop = self._run_probe(" in body
    assert "with self._averaged(replicas=True):\n                stop = self._probe_finish(" in body
    # the snapshots sent to another GPU or a helper are taken inside it
    assert body.count("with self._averaged():\n            state = lora_mod.lora_state(") >= 4
    # training state (resume) keeps the raw weights, the ones the optimizer's own state belongs to
    state = body[body.index("    def save_state("):]
    state = state[:state.index("    def load_state(")] if "    def load_state(" in state else state[:3000]
    assert "_averaged" not in state
    # the optimizer is wired in where it is built
    assert "self.sf_optimizer = optimizer" in body


# ------------------------------------------------------------------------------------------------ what it refuses
@pytest.mark.parametrize("change, match", [
    ({"learning_rate": 1e-4}, "learning_rate to 1.0"),
    ({"lora_ema": 0.98}, "lora_ema to 0"),
    ({"max_grad_norm": 1.0}, "max_grad_norm to 0"),
    ({"finetune": True}, "not a full fine-tune"),
    ({"race": True}, "cannot be raced"),
    ({"multi_gpu": "model_split", "devices": "cuda:0,cuda:1"}, "model_split"),
    ({"per_image_lr": True}, "per_image_lr"),
    ({"likeness_lr_control": True}, "likeness_lr_control"),
    ({"lora_plus_ratio": 16.0}, "lora_plus_ratio"),
    ({"oft_scaled_lr": True}, "oft_scaled_lr"),
    ({"weight_noise": 0.01}, "weight_noise"),
    ({"reward_steps": 10}, "reward"),
])
def test_validate_refuses(change, match):
    with pytest.raises(ValueError, match=match):
        cfg_of(**change).validate()


def test_a_race_row_cannot_pick_it_either():
    base = TrainConfig(optimizer="adamw8bit", race=True, probe_every=10, face_refs=["ref.png"],
                       race_configs=[{"name": "a"}, {"name": "b", "optimizer": "prodigyplus", "learning_rate": 1.0,
                                                    "lora_ema": 0.0, "max_grad_norm": 0.0}])
    with pytest.raises(ValueError, match="race configuration 'b'.*cannot be raced"):
        base.validate()


def test_the_other_optimizers_never_see_these_rules():
    TrainConfig(optimizer="adamw8bit", lora_ema=0.98, max_grad_norm=1.0, learning_rate=1e-4).validate()


def test_data_parallel_and_the_expert_pair_are_not_refused():
    cfg_of(multi_gpu="data_parallel", devices="cuda:0,cuda:1").validate()


def test_the_vendored_file_keeps_its_licence_and_has_no_print():
    path = Path(ProdigyPlusScheduleFree.__module__.replace(".", "/") + ".py")
    text = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
    assert "Apache License, Version 2.0" in text[:1500] and "Logan Booker" in text[:1500]
    assert "prodigy-plus-schedule-free" in text[:600] and "v2.0.1" in text[:600]
    assert "\nprint(" not in text and " print(" not in text


def test_a_real_save_writes_the_average_and_leaves_training_its_own(monkeypatch, tmp_path):
    t, opt = stepped()
    y = [p.detach().clone() for p in (t[0], t[1])]
    me = T.Trainer.__new__(T.Trainer)
    me.cfg, me.job_dir, me.race, me.ema, me.dp = cfg_of(job_name="job"), tmp_path, None, None, None
    me.sf_optimizer, me._sf_applied, me.arch = opt, False, types.SimpleNamespace(lora_format="x")
    me.status = types.SimpleNamespace(data={"saved": []}, write=lambda: None)
    me._prune_saved = lambda *a, **k: None
    monkeypatch.setattr(T, "arch_metadata", lambda arch: {})
    monkeypatch.setattr(T, "base_model_name", lambda cfg: "base")
    written = []

    def save_adapter(injected, path, meta, dtype):
        written.append([p.detach().clone() for p in (t[0], t[1])])
        return [Path(path)]

    me._save_adapter = save_adapter
    me.save(None, 6)
    me.save(None, 6, final=True)
    assert len(written) == 2
    for got in written:
        assert not any(torch.equal(g, yy) for g, yy in zip(got, y))  # the average, not the weights training steps on
    assert all(torch.equal(p.detach(), yy) for p, yy in zip((t[0], t[1]), y))
    assert opt.param_groups[0]["train_mode"] is True


def test_the_webui_locks_are_what_validate_wants_and_the_wizard_does_not_offer_it():
    import webui

    cfg = TrainConfig(optimizer="prodigyplus", **webui.PRODIGYPLUS_LOCKS)
    cfg.validate()  # picking it in the form (rate 1.0, average 0, clip 0) gives a config that starts
    assert "schedule" in webui.schedule_reason(cfg)
    card = next(e for e in webui.EXPERIMENTS if e["key"] == "optimizer")
    assert "prodigyplus" not in card["options"]
    assert not any("prodigyplus" in str(v) for v in webui.MODEL_WIZARD_AUTO.values())
    recs = webui.wizard_recommendations(TrainConfig(optimizer="prodigyplus", **webui.PRODIGYPLUS_LOCKS), None, [], None)
    assert recs["optimizer"][0] != "prodigyplus" and "learning_rate" not in recs  # (no 1e-4 for its 1.0)


def test_the_config_field_round_trips():
    cfg = cfg_of(prodigyplus_args="d0=1e-4 use_bias_correction=True")
    again = TrainConfig.from_dict(cfg.to_dict())
    assert dataclasses.asdict(again) == dataclasses.asdict(cfg)
    again.validate()


# ------------------------------------------------------------------------------------------------ per-row OrthoGrad
def _opt_for(p, **kw):
    return ProdigyPlusScheduleFree([p], use_orthograd=True, **kw)


def _per_row_reference(p, grad):
    """adv_optm 2.6.7's per_row_ortho_project, copied: what orthograd_per_row_ has to match."""
    import math
    g2, p2 = grad.view(grad.shape[0], -1).float().clone(), p.view(p.shape[0], -1).float()
    lb = 1 / math.sqrt(g2.shape[1])
    target = g2.norm(p=2, dim=1, keepdim=True).clamp_min_(lb)
    proj = torch.sum(p2 * g2, dim=1, keepdim=True) / torch.sum(p2 * p2, dim=1, keepdim=True).add_(1e-30)
    g2.addcmul_(proj, p2, value=-1.0)
    g2.mul_(target / g2.norm(p=2, dim=1, keepdim=True).clamp_min_(lb))
    return g2.view(grad.shape)


def test_per_row_orthograd_makes_every_row_orthogonal_and_keeps_its_length():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(6, 5, 3, generator=g)  # (3D, like a conv: rows are the first dimension)
    w[0] *= 100  # one big row: the whole-tensor version lets it set the projection for all
    grad = torch.randn(6, 5, 3, generator=g) + w * 0.3
    opt = _opt_for(torch.nn.Parameter(w.clone()))
    want = _per_row_reference(w, grad)
    out = opt.orthograd_(w, grad.clone(), per_row=True)
    assert out.shape == grad.shape and torch.allclose(out, want, atol=1e-6)
    rows_w, rows_o, rows_g = w.view(6, -1), out.view(6, -1), grad.view(6, -1)
    cos = (rows_w * rows_o).sum(1) / (rows_w.norm(dim=1) * rows_o.norm(dim=1))
    assert cos.abs().max() < 1e-5
    assert torch.allclose(rows_o.norm(dim=1), rows_g.norm(dim=1), rtol=1e-5)
    whole = opt.orthograd_(w, grad.clone())  # the whole-tensor version leaves the small rows' components in
    whole_cos = (rows_w * whole.view(6, -1)).sum(1) / (rows_w.norm(dim=1) * whole.view(6, -1).norm(dim=1))
    assert whole_cos[1:].abs().max() > 1e-2


def test_orthograd_leaves_a_zero_weight_alone_without_the_early_return():
    """A LoRA up matrix starts at zero: both versions must hand its update back as it was (the old per-tensor
    `p.norm() <= 1e-30` check, which synced the GPU every step, is gone)."""
    zero, grad = torch.zeros(48, 8), torch.randn(48, 8)
    opt = _opt_for(torch.nn.Parameter(zero.clone()))
    assert torch.allclose(opt.orthograd_(zero, grad.clone()), grad)
    assert torch.allclose(opt.orthograd_(zero, grad.clone(), per_row=True), grad)


def test_per_row_falls_back_to_the_whole_tensor_for_a_vector():
    g = torch.Generator().manual_seed(2)
    w, grad = torch.randn(10, generator=g), torch.randn(10, generator=g)
    opt = _opt_for(torch.nn.Parameter(w.clone()))
    assert torch.equal(opt.orthograd_(w, grad.clone(), per_row=True), opt.orthograd_(w, grad.clone()))


def test_orthograd_per_row_is_an_arg_and_trains():
    assert parse_prodigyplus_args(FAST + " orthograd_per_row=True")["orthograd_per_row"] is True
    assert not T.build_optimizer(cfg_of(), [torch.nn.Parameter(torch.randn(4, 4))]).param_groups[0]["orthograd_per_row"]
    t = toy()
    opt = build(t, FAST + " orthograd_per_row=True")
    assert opt.param_groups[0]["orthograd_per_row"] is True
    before = loss_of(*t).item()
    run(opt, t, 40)
    opt.eval()
    after = loss_of(*t).item()
    assert after < before and torch.isfinite(torch.tensor(after))


def test_an_old_optimizer_state_without_the_key_still_steps():
    """A resume state saved before 4.155.0 has no orthograd_per_row in its group: the step reads it with a default."""
    t = toy()
    opt = build(t)
    run(opt, t, 2)
    sd = opt.state_dict()
    for grp in sd["param_groups"]:
        grp.pop("orthograd_per_row", None)
    opt2 = build(t)
    opt2.load_state_dict(sd)
    opt2.param_groups[0].pop("orthograd_per_row", None)
    run(opt2, t, 2)


@pytest.mark.parametrize("args", [PRODIGYPLUS_DEFAULT_ARGS, "d0=1e-5 eps=1e-8 factored=False split_groups=False"])
def test_a_batched_step_is_the_step_of_each_tensor_alone(args):
    """Tensors of one shape step together (step_batches): the same rate, weights and state as one at a time, within
    fp32 rounding (a stack's dot products and norms add up in another order)."""
    torch.manual_seed(0)
    shapes = [(4, 48), (48, 4), (48,)] * 3 + [(5, 7)]
    a = [torch.nn.Parameter(torch.randn(s) * (0.1 if s[0] != 48 else 0.0)) for s in shapes]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    goal = [torch.randn(s) for s in shapes]
    cfg = cfg_of(prodigyplus_args=args)
    alone, batched = (T.build_optimizer(cfg, [{"params": ps[:5]}, {"params": ps[5:]}]) for ps in (a, b))
    alone.BATCH_MAX_NUMEL = 0
    batched.BATCH_CHUNK_NUMEL = 2 * 4 * 48  # chunks of two, and one left over
    for k in range(40):
        for i, (p, q, t) in enumerate(zip(a, b, goal)):
            noise = torch.randn_like(p)  # (a gradient along the weight itself leaves OrthoGrad only its rounding)
            p.grad = None if i == k % 7 else (p.detach() - t + noise) * 1e-2
            q.grad = None if p.grad is None else (q.detach() - t + noise) * 1e-2
        alone.step()
        batched.step()
    for ga, gb in zip(alone.param_groups, batched.param_groups):
        assert ga["d"] > ga["d0"] and ga["d"] == pytest.approx(gb["d"], rel=1e-5) and ga["k"] == gb["k"] == 41
        assert ga["weight_sum"] == pytest.approx(gb["weight_sum"], rel=1e-5)
    for p, q in zip(a, b):
        sp, sq = alone.state[p], batched.state[q]
        assert torch.allclose(p, q, rtol=1e-4, atol=1e-6) and torch.allclose(sp["z"], sq["z"], rtol=1e-4, atol=1e-6)
        assert sp.keys() == sq.keys()
