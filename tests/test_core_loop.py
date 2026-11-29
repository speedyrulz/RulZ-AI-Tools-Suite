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


# ---- stop hook, periodic hook, checkpoint hook

def test_without_hooks_nothing_changes(tmp_path):
    stage = fakes.FakeFlowStage()
    result = train(stage, stage.make_items(), LoopConfig(steps=4, output_dir=str(tmp_path)))
    assert result.step == 4 and result.stopped is False and len(result.losses) == 4


def test_should_stop_ends_early_with_a_final_checkpoint(tmp_path):
    stage = fakes.FakeFlowStage()
    cfg = LoopConfig(steps=20, lr=1e-3, save_every=100, output_dir=str(tmp_path))
    seen, saved = [], []
    result = train(stage, stage.make_items(), cfg, on_step=lambda s, loss, lr: seen.append(s),
                   should_stop=lambda: len(seen) >= 3, on_checkpoint=saved.append)
    assert result.stopped is True and result.step == 3 and len(result.losses) == 3
    assert [p.name for p in result.checkpoints] == ["checkpoint-000003"] and saved == result.checkpoints
    assert (tmp_path / "checkpoint-000003" / "state.json").is_file()
    again = train(stage, stage.make_items(), LoopConfig(steps=5, lr=1e-3), resume_from=result.checkpoints[0])
    assert again.step == 5 and len(again.losses) == 2  # the stopped run can be continued


def test_stop_on_a_checkpoint_step_saves_only_once(tmp_path):
    stage = fakes.FakeFlowStage()
    cfg = LoopConfig(steps=20, save_every=2, output_dir=str(tmp_path))
    done = []
    result = train(stage, stage.make_items(), cfg, on_step=lambda s, loss, lr: done.append(s),
                   should_stop=lambda: len(done) >= 4)
    assert [p.name for p in result.checkpoints] == ["checkpoint-000002", "checkpoint-000004"]
    assert result.stopped


def test_stop_requested_during_the_last_step_ends_stopped(tmp_path):
    stage = fakes.FakeFlowStage()
    done = []
    result = train(stage, stage.make_items(), LoopConfig(steps=3, output_dir=str(tmp_path)),
                   on_step=lambda s, loss, lr: done.append(s), should_stop=lambda: len(done) >= 3)
    assert result.step == 3 and result.stopped is True  # asked after the last step too
    assert [p.name for p in result.checkpoints] == ["checkpoint-000003"]  # the last step's checkpoint, once
    one = train(fakes.FakeFlowStage(), stage.make_items(), LoopConfig(steps=1), should_stop=lambda: True)
    assert one.step == 1 and one.stopped is True  # a one-step run honours STOP
    first = train(fakes.FakeFlowStage(), stage.make_items(), LoopConfig(steps=3), should_stop=lambda: True)
    assert first.step == 1 and first.stopped is True  # the first question comes after step 1


def test_on_resume_gets_the_restored_step_only_when_resuming(tmp_path):
    stage = fakes.FakeFlowStage()
    seen = []
    first = train(stage, stage.make_items(), LoopConfig(steps=3, output_dir=str(tmp_path)), on_resume=seen.append)
    assert seen == []
    again = train(stage, stage.make_items(), LoopConfig(steps=3), resume_from=first.checkpoints[-1],
                  on_resume=seen.append)
    assert seen == [3] and again.step == 3 and again.losses == []


def test_stop_without_output_dir_still_stops():
    stage = fakes.FakeFlowStage()
    result = train(stage, stage.make_items(), LoopConfig(steps=10), should_stop=lambda: True)
    assert result.step == 1 and result.stopped and result.checkpoints == []


def test_every_steps_runs_in_eval_mode_without_grad_and_training_resumes():
    stage = fakes.FakeFlowStage()
    nets = stage.load_trainable(LoopConfig())
    calls, train_flags = [], []

    def hook(step):
        calls.append((step, nets["net"].training, torch.is_grad_enabled()))

    def on_step(step, loss, lr):
        train_flags.append(nets["net"].training)

    train(stage, stage.make_items(), LoopConfig(steps=9, lr=1e-3), nets=nets, on_step=on_step,
          every_steps=[(4, hook), (3, lambda s: calls.append((f"three-{s}", None, None)))])
    assert [c[0] for c in calls if isinstance(c[0], int)] == [4, 8]
    assert all(c[1] is False and c[2] is False for c in calls if isinstance(c[0], int))
    assert [c[0] for c in calls if not isinstance(c[0], int)] == ["three-3", "three-6", "three-9"]
    assert all(train_flags) and nets["net"].training  # every step trained in train mode, including after a hook


def test_a_hook_cannot_change_the_training_random_state():
    def run(with_hook):
        stage = fakes.FakeFlowStage()
        nets = stage.load_trainable(LoopConfig())
        hooks = [(2, lambda s: torch.randn(100))] if with_hook else []
        train(stage, stage.make_items(), LoopConfig(steps=6, lr=1e-2, caption_dropout=0.3), nets=nets,
              every_steps=hooks)
        return torch.get_rng_state()

    torch.manual_seed(0)
    plain = run(False)
    torch.manual_seed(0)
    assert torch.equal(plain, run(True))


def test_the_hook_runs_on_the_last_step_and_a_zero_interval_is_ignored():
    stage = fakes.FakeFlowStage()
    steps = []
    train(stage, stage.make_items(), LoopConfig(steps=8), every_steps=[(4, steps.append), (0, steps.append)])
    assert steps == [4, 8]


def test_the_net_keeps_its_mode_when_a_hook_fails():
    stage = fakes.FakeFlowStage()
    nets = stage.load_trainable(LoopConfig())

    def bad(step):
        raise RuntimeError("render failed")

    with pytest.raises(RuntimeError):
        train(stage, stage.make_items(), LoopConfig(steps=4), nets=nets, every_steps=[(2, bad)])
    assert nets["net"].training
