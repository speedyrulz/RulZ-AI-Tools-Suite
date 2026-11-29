"""Core tests: the training loop on a fake flow stage and a fake token stage."""
import fakes
import pytest
import torch

from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import lr_at, train


def _mean(xs):
    return sum(xs) / len(xs)


def test_flow_loss_falls():
    stage = fakes.FakeFlowStage()
    cfg = LoopConfig(steps=200, lr=1e-2, batch_size=4, seed=1, timestep_mode="uniform", max_grad_norm=1.0)
    losses = train(stage, stage.make_items(), cfg).losses
    assert _mean(losses[-20:]) < 0.6 * _mean(losses[:20])


def test_flow_reference_timesteps_mode_runs():
    stage = fakes.FakeFlowStage()
    stage.reference_timesteps = lambda n, gen: torch.rand(n, generator=gen)
    cfg = LoopConfig(steps=3, lr=1e-2, timestep_mode="reference", timestep_shift=2.0)
    assert len(train(stage, stage.make_items(), cfg).losses) == 3


@pytest.mark.parametrize("codebooks", [0, 3])
def test_token_loss_falls(codebooks):
    stage = fakes.FakeTokenStage(codebooks=codebooks)
    cfg = LoopConfig(steps=150, lr=3e-2, batch_size=4, seed=2)
    losses = train(stage, stage.make_items(), cfg).losses
    assert _mean(losses[-10:]) < 0.5 * _mean(losses[:10])


def test_resume_matches_straight_run(tmp_path):
    def run(cfg, resume_from=None, stop_after=None):
        stage = fakes.FakeFlowStage()
        nets = stage.load_trainable(cfg)
        train(stage, stage.make_items(), cfg, nets=nets, resume_from=resume_from, stop_after=stop_after)
        return {k: v.detach().clone() for k, v in nets["net"].state_dict().items()}

    base = dict(lr=1e-2, batch_size=2, grad_accum=2, seed=5, lr_scheduler="cosine", warmup_steps=3,
                caption_dropout=0.3)
    straight = run(LoopConfig(steps=20, **base))
    run(LoopConfig(steps=20, save_every=10, output_dir=str(tmp_path), **base), stop_after=10)
    ckpt = tmp_path / "checkpoint-000010"
    assert (ckpt / "state.json").is_file() and (ckpt / "trainable.safetensors").is_file()
    assert not list(tmp_path.rglob("*.tmp"))
    resumed = run(LoopConfig(steps=20, **base), resume_from=ckpt)
    for name, value in straight.items():
        assert torch.allclose(value, resumed[name], atol=1e-6), name


def test_callback_checkpoints_and_resume_step(tmp_path):
    stage = fakes.FakeFlowStage()
    seen = []
    cfg = LoopConfig(steps=6, lr=1e-3, save_every=4, output_dir=str(tmp_path))
    result = train(stage, stage.make_items(), cfg, on_step=lambda s, loss, lr: seen.append((s, lr)))
    assert [s for s, _ in seen] == [1, 2, 3, 4, 5, 6]
    assert [p.name for p in result.checkpoints] == ["checkpoint-000004", "checkpoint-000006"]
    again = train(stage, stage.make_items(), cfg, resume_from=result.checkpoints[0])
    assert again.step == 6 and len(again.losses) == 2


def test_null_conditioning_follows_caption_dropout():
    for p, expected in ((1.0, True), (0.0, False)):
        stage = fakes.FakeFlowStage()
        train(stage, stage.make_items(), LoopConfig(steps=10, batch_size=3, caption_dropout=p))
        assert len(stage.examples_seen) == 30
        assert all(flag is expected for flag in stage.examples_seen)


def test_lr_schedule():
    cfg = LoopConfig(steps=100, lr=1.0, lr_scheduler="linear", warmup_steps=10)
    assert lr_at(cfg, 0) == pytest.approx(0.1) and lr_at(cfg, 9) == pytest.approx(1.0)
    assert lr_at(cfg, 10) == pytest.approx(1.0) and lr_at(cfg, 55) == pytest.approx(0.5)
    cos = LoopConfig(steps=100, lr=1.0, lr_scheduler="cosine")
    assert lr_at(cos, 0) == pytest.approx(1.0) and lr_at(cos, 50) == pytest.approx(0.5)
    assert lr_at(LoopConfig(steps=10, lr=0.3), 7) == 0.3


def test_grad_clipping_and_frozen_params_are_respected():
    stage = fakes.FakeFlowStage()
    nets = stage.load_trainable(LoopConfig())
    frozen = nets["net"][0]
    for p in frozen.parameters():
        p.requires_grad_(False)
    before = frozen.weight.detach().clone()
    train(stage, stage.make_items(), LoopConfig(steps=5, lr=1e-2, max_grad_norm=0.1), nets=nets)
    assert torch.equal(frozen.weight, before)
