"""The weight average (EMA) of the LoRA loop: renders and the final weights use it, checkpoints keep both, resume
restores it, and off changes nothing."""
import fakes
import pytest
import torch
from safetensors.torch import load_file

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.ema import EMA_FILE, ParamEMA, checkpoint_weights_file
from rulzmusic.core.loop import train


def weights(nets):
    return {k: v.detach().clone() for k, v in nets["net"].named_parameters() if v.requires_grad}


def test_param_ema_math():
    p = torch.nn.Parameter(torch.zeros(3))
    ema = ParamEMA({"p": p}, 0.5)
    with torch.no_grad():
        p.fill_(1.0)
    d = ema.update()
    assert d == pytest.approx(0.1)  # warm-up: (1 + 0) / (10 + 0)
    assert torch.allclose(ema.shadow["p"], torch.full((3,), 0.9))
    with ema.applied():
        assert torch.allclose(p, torch.full((3,), 0.9))
        with ema.applied():  # nested: no-op
            pass
        with pytest.raises(RuntimeError):
            ema.update()
    assert torch.allclose(p, torch.ones(3))
    capped = ParamEMA({"p": p}, 0.99, total_examples=8)
    assert capped.example_decay(10**6) == pytest.approx(0.5)  # 1 - 4 / 8
    with pytest.raises(ValueError):
        ParamEMA({"p": p}, 1.0)
    with pytest.raises(ValueError):
        LoopConfig(ema_decay=1.0)


def test_off_is_the_plain_loop(tmp_path):
    def run(cfg):
        stage = fakes.FakeFlowStage()
        nets = stage.load_trainable(cfg)
        train(stage, stage.make_items(), cfg, nets=nets)
        return weights(nets)

    a = run(LoopConfig(steps=8, lr=1e-2, seed=3))
    b = run(LoopConfig(steps=8, lr=1e-2, seed=3, ema_decay=0.0))
    for k in a:
        assert torch.equal(a[k], b[k])


def test_renders_use_the_average_and_the_run_ends_on_it(tmp_path):
    cfg = LoopConfig(steps=12, lr=5e-2, seed=4, save_every=6, output_dir=str(tmp_path), ema_decay=0.9)
    stage = fakes.FakeFlowStage()
    nets = stage.load_trainable(cfg)
    seen = {}

    def render(step):
        seen[step] = weights(nets)

    result = train(stage, stage.make_items(), cfg, nets=nets, every_steps=[(6, render)])
    ckpt = result.checkpoints[-1]
    raw = load_file(str(ckpt / "trainable.safetensors"))
    avg = load_file(str(ckpt / EMA_FILE))
    assert checkpoint_weights_file(ckpt) == ckpt / EMA_FILE
    final = weights(nets)
    for name, value in final.items():
        key = next(k for k in avg if k.endswith(name))
        assert torch.allclose(value, avg[key].to(value.dtype))  # the run ends on the average
        assert torch.allclose(seen[12][name], avg[key].to(value.dtype))  # and rendered with it
        assert not torch.allclose(raw[key], avg[key])  # the raw weights are kept for resuming
    assert (ckpt / "ema.json").is_file()


def test_resume_restores_the_average(tmp_path):
    base = dict(lr=1e-2, seed=5, ema_decay=0.8)

    def run(cfg, resume_from=None, stop_after=None):
        stage = fakes.FakeFlowStage()
        nets = stage.load_trainable(cfg)
        train(stage, stage.make_items(), cfg, nets=nets, resume_from=resume_from, stop_after=stop_after)
        return weights(nets)

    straight = run(LoopConfig(steps=10, **base))
    run(LoopConfig(steps=10, save_every=5, output_dir=str(tmp_path), **base), stop_after=5)
    resumed = run(LoopConfig(steps=10, **base), resume_from=tmp_path / "checkpoint-000005")
    for k in straight:
        assert torch.allclose(straight[k], resumed[k], atol=1e-6), k


def test_checkpoint_without_average_exports_its_weights(tmp_path):
    cfg = LoopConfig(steps=2, lr=1e-2, output_dir=str(tmp_path))
    stage = fakes.FakeFlowStage()
    result = train(stage, stage.make_items(), cfg)
    assert checkpoint_weights_file(result.checkpoints[-1]).name == "trainable.safetensors"


def test_form_race_and_finetune():
    from rulzmusic import race_plan
    from rulzmusic.train import RunConfig
    from rulzmusic.webui import runconfig

    form = runconfig.form_defaults("/out", "/ds")
    assert "ema_decay" not in runconfig.to_config(form)["train"]  # off: left out for older instances
    form["ema_decay"] = 0.98
    assert runconfig.to_config(form)["train"]["ema_decay"] == 0.98
    runconfig.apply_finetune_switch(form, True)
    assert form["ema_decay"] == 0.0
    assert race_plan.parse_values("ema_decay", "0, 0.98") == [0.0, 0.98]
    with pytest.raises(ValueError):
        race_plan.parse_values("ema_decay", "0, 1")
    cfg = {"family": "acestep15", "model": {}, "train": {"ema_decay": 0.9}}
    assert "ema_decay" not in race_plan.apply_setting(cfg, "ema_decay", 0.0)["train"]
    assert race_plan.apply_setting(cfg, "ema_decay", 0.95)["train"]["ema_decay"] == 0.95
    with pytest.raises(ValueError, match="weight average"):
        RunConfig.from_dict({"family": "acestep15", "dataset": "d", "output_dir": "o", "train": {"ema_decay": 0.9},
                             "finetune": {"enabled": True}})
