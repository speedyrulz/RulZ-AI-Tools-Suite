"""Shared-loop protection (M10): with fine-tune off, core.loop.train is the loop it was before the fine-tune path.

Two guards. (1) A frozen copy of `train` as it was before M10 (commit 8650210c, `_train_before_m10` below) runs the
same fixed-seed scenarios in this process: the loss sequence and every checkpoint tensor (trainable, optimizer, RNG)
must be bit-identical. That holds on any machine. (2) Golden losses recorded from the unmodified loop on the
owner's PC (2026-12-02, torch 2.9.1 CPU) catch a change both copies would share (a helper such as lr_at or
save_checkpoint); they are compared within a small relative tolerance, because another CPU's math library may round
the last bits differently.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import fakes
import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from rulzmusic.core import loop as L
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.losses import masked_ce, masked_mse
from rulzmusic.core.timesteps import sample_timesteps
from rulzmusic.core.window import pick_window


# ---------------------------------------------------------------- the loop before M10 (verbatim body, frozen)
def _train_before_m10(stage, items: Sequence[Any], cfg: LoopConfig, *, nets=None, optimizer_factory=None,
                      on_step=None, resume_from=None, stop_after=None, should_stop=None,
                      every_steps: Sequence[tuple[int, Callable[[int], None]]] = (), save_steps: Iterable[int] = (),
                      on_checkpoint=None, on_resume=None) -> L.TrainResult:
    save_steps = set(save_steps)
    if stage.objective not in ("flow", "tokens"):
        raise ValueError(f"unknown objective {stage.objective!r}")
    if not items:
        raise ValueError("no items to train on")
    if nets is None:
        torch.manual_seed(cfg.seed)
        nets = stage.load_trainable(cfg)
    for net in nets.values():
        net.train()
    params = L.trainable_parameters(nets)
    if not params:
        raise ValueError("no trainable parameters (nothing has requires_grad)")
    make_optimizer = optimizer_factory or getattr(stage, "make_optimizer", None) or L.default_optimizer
    optimizer = make_optimizer(list(params.values()), cfg.lr)
    device = next(iter(params.values())).device

    gen = torch.Generator().manual_seed(cfg.seed)
    data_rng = np.random.default_rng(cfg.seed)
    start = 0
    if resume_from is not None:
        start = L.load_checkpoint(Path(resume_from), params, optimizer, gen, data_rng)
        if on_resume is not None:
            on_resume(start)

    out_dir = Path(cfg.output_dir) if cfg.output_dir else None
    result = L.TrainResult(step=start)
    policy = stage.window_policy()

    def micro_batch() -> torch.Tensor:
        examples = []
        for _ in range(cfg.batch_size):
            cached = items[int(data_rng.integers(0, len(items)))]
            window = pick_window(data_rng, stage.song_length(cached), stage.max_frames, stage.crop_multiple, policy)
            drop_cond = bool(data_rng.random() < cfg.caption_dropout)
            examples.append(stage.make_example(cached, window, data_rng, drop_cond))
        batch = L._to_device(stage.collate(examples), device)
        if stage.objective == "flow":
            x0 = batch["latents"].float()
            noise = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device)
            reference = stage.reference_timesteps
            if "batch" in inspect.signature(reference).parameters:
                reference = lambda n, g: stage.reference_timesteps(n, g, batch=batch)  # noqa: E731
            t = sample_timesteps(x0.shape[0], gen, cfg.timestep_mode, mean=cfg.timestep_mean,
                                 std=cfg.timestep_std, shift=cfg.timestep_shift,
                                 reference=reference).to(device)
            s = t.view(-1, *([1] * (x0.ndim - 1)))
            x_t = (1 - s) * x0 + s * noise
            pred = stage.predict(nets, batch, x_t, t)
            flow_loss = getattr(stage, "flow_loss", None)
            if callable(flow_loss):
                return flow_loss(pred, noise - x0, batch)
            return masked_mse(pred, noise - x0, batch["frame_mask"])
        logits, targets, mask = stage.logits_and_targets(nets, batch)
        return masked_ce(logits, targets, mask)

    end = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
    for step in range(start, end):
        lr = L.lr_at(cfg, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg.grad_accum):
            loss = micro_batch()
            (loss / cfg.grad_accum).backward()
            total += float(loss.detach()) / cfg.grad_accum
        if cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(list(params.values()), cfg.max_grad_norm)
        optimizer.step()
        done = step + 1
        result.step = done
        result.losses.append(total)
        if on_step is not None:
            on_step(done, total, lr)
        saved = False
        if out_dir is not None and ((cfg.save_every and done % cfg.save_every == 0) or done in save_steps or done == end):
            result.checkpoints.append(L.save_checkpoint(out_dir / f"checkpoint-{done:06d}", done, params,
                                                        optimizer, gen, data_rng))
            saved = True
            if on_checkpoint is not None:
                on_checkpoint(result.checkpoints[-1])
        for every, fn in every_steps:
            if every > 0 and done % every == 0:
                with L.eval_mode(nets):
                    fn(done)
        if should_stop is not None and should_stop():
            if out_dir is not None and not saved:
                result.checkpoints.append(L.save_checkpoint(out_dir / f"checkpoint-{done:06d}", done, params,
                                                            optimizer, gen, data_rng))
                if on_checkpoint is not None:
                    on_checkpoint(result.checkpoints[-1])
            result.stopped = True
            break
    return result


# ---------------------------------------------------------------- the scenarios
def _checkpoint_tensors(paths: list[Path]) -> dict[str, torch.Tensor]:
    out = {}
    for p in paths:
        for f in ("trainable.safetensors", "optimizer.safetensors", "rng.safetensors"):
            for k, v in load_file(str(p / f)).items():
                out[f"{p.name}/{f}/{k}"] = v
        meta = json.loads((p / "state.json").read_text(encoding="utf-8"))
        meta.pop("optimizer")  # its tensors are compared above; the rest (step, data RNG, names) here
        out[f"{p.name}/state"] = meta
    return out


def run_scenario(train_fn, name: str, out: Path) -> tuple[list[float], dict[str, Any], list[int]]:
    """(losses, checkpoint contents, callback log) of one fixed-seed run."""
    events: list[int] = []
    if name == "flow":  # accumulation, warm-up + cosine, caption dropout, periodic saves, a sample callback
        stage = fakes.FakeFlowStage()
        cfg = LoopConfig(steps=12, lr=1e-2, batch_size=2, grad_accum=2, lr_scheduler="cosine", warmup_steps=3,
                         caption_dropout=0.3, seed=7, save_every=5, output_dir=str(out))
        res = train_fn(stage, stage.make_items(), cfg, every_steps=[(4, lambda s: events.append(s))],
                       on_step=lambda s, loss, lr: events.append(-s))
    elif name == "tokens_stop":  # token objective, codebooks, a stop request that saves where it stops
        stage = fakes.FakeTokenStage(codebooks=2)
        cfg = LoopConfig(steps=10, lr=3e-2, batch_size=3, seed=3, lr_scheduler="linear", output_dir=str(out))
        n = {"k": 0}

        def stop():
            n["k"] += 1
            return n["k"] >= 6
        res = train_fn(stage, stage.make_items(), cfg, should_stop=stop, save_steps=[2])
    elif name == "resume":  # a checkpoint at 4, then the rest from it
        stage = fakes.FakeFlowStage(seed=2)
        base = dict(steps=9, lr=5e-3, batch_size=2, grad_accum=3, seed=11, lr_scheduler="linear", warmup_steps=2,
                    timestep_mode="uniform", output_dir=str(out))
        first = train_fn(stage, stage.make_items(), LoopConfig(**base), stop_after=4)
        stage2 = fakes.FakeFlowStage(seed=2)
        res = train_fn(stage2, stage2.make_items(), LoopConfig(**base), resume_from=first.checkpoints[-1],
                       on_resume=lambda s: events.append(1000 + s))
        res.losses = first.losses + res.losses
        res.checkpoints = first.checkpoints + res.checkpoints
    else:
        raise ValueError(name)
    return res.losses, _checkpoint_tensors(res.checkpoints), events


SCENARIOS = ("flow", "tokens_stop", "resume")

# recorded from the unmodified loop (commit 8650210c) on 2026-12-02, torch 2.9.1 CPU
GOLDEN_LOSSES: dict[str, list[float]] = {
    "flow": [1.4104486107826233, 1.267706573009491, 1.1868217587471008, 1.2354717254638672, 1.152464509010315,
             0.8177433609962463, 0.9697748720645905, 0.6832053661346436, 0.8722908198833466, 0.7812565565109253,
             0.7202332019805908, 0.6192524433135986],
    "tokens_stop": [3.031726360321045, 2.5012412071228027, 2.0739266872406006, 1.7330788373947144,
                    1.4831725358963013, 1.2808904647827148],
    "resume": [1.5169674158096311, 1.113871653874715, 1.2136515776316323, 1.168211579322815, 1.004927635192871,
               0.9140703678131104, 1.001287857691447, 0.9542468984921773, 0.8789418935775757],
}
# sum of |x| of each saved trainable tensor, same recording
GOLDEN_CHECKPOINTS: dict[str, dict[str, float]] = {
    "flow": {
        "checkpoint-000005/trainable.safetensors/net.0.bias": 11.091078078374267,
        "checkpoint-000005/trainable.safetensors/net.0.weight": 93.05242353724316,
        "checkpoint-000005/trainable.safetensors/net.2.bias": 0.21412059664726257,
        "checkpoint-000005/trainable.safetensors/net.2.weight": 17.09982635639608,
        "checkpoint-000010/trainable.safetensors/net.0.bias": 10.944825295358896,
        "checkpoint-000010/trainable.safetensors/net.0.weight": 94.65944215466152,
        "checkpoint-000010/trainable.safetensors/net.2.bias": 0.22928760573267937,
        "checkpoint-000010/trainable.safetensors/net.2.weight": 18.819111066521145,
        "checkpoint-000012/trainable.safetensors/net.0.bias": 10.930077543482184,
        "checkpoint-000012/trainable.safetensors/net.0.weight": 94.77152477754134,
        "checkpoint-000012/trainable.safetensors/net.2.bias": 0.22993282973766327,
        "checkpoint-000012/trainable.safetensors/net.2.weight": 18.920335732254898,
    },
    "tokens_stop": {
        "checkpoint-000002/trainable.safetensors/lm.emb.weight": 129.04722817242146,
        "checkpoint-000002/trainable.safetensors/lm.head.bias": 2.5868108365684748,
        "checkpoint-000002/trainable.safetensors/lm.head.weight": 42.38616559095681,
        "checkpoint-000006/trainable.safetensors/lm.emb.weight": 129.72248991765082,
        "checkpoint-000006/trainable.safetensors/lm.head.bias": 2.3897780245169997,
        "checkpoint-000006/trainable.safetensors/lm.head.weight": 46.39691407652572,
    },
    "resume": {
        "checkpoint-000004/trainable.safetensors/net.0.bias": 11.972902172245085,
        "checkpoint-000004/trainable.safetensors/net.0.weight": 90.40978653612547,
        "checkpoint-000004/trainable.safetensors/net.2.bias": 0.3026224374771118,
        "checkpoint-000004/trainable.safetensors/net.2.weight": 15.907474647276103,
        "checkpoint-000009/trainable.safetensors/net.0.bias": 11.94453538954258,
        "checkpoint-000009/trainable.safetensors/net.0.weight": 90.81144493859028,
        "checkpoint-000009/trainable.safetensors/net.2.bias": 0.29659539088606834,
        "checkpoint-000009/trainable.safetensors/net.2.weight": 16.233631665527355,
    },
}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


@pytest.mark.parametrize("name", SCENARIOS)
def test_fine_tune_off_is_bit_identical_to_the_loop_before(name, tmp_path):
    old_losses, old_ckpt, old_events = run_scenario(_train_before_m10, name, tmp_path / "old")
    new_losses, new_ckpt, new_events = run_scenario(L.train, name, tmp_path / "new")
    assert [x.hex() for x in new_losses] == [x.hex() for x in old_losses]
    assert new_events == old_events
    assert set(new_ckpt) == set(old_ckpt) and old_ckpt
    bad = [k for k in old_ckpt if not _same(old_ckpt[k], new_ckpt[k])]
    assert not bad, f"checkpoint contents differ: {bad[:5]}"


@pytest.mark.parametrize("name", SCENARIOS)
def test_losses_and_checkpoints_match_the_recorded_golden_values(name, tmp_path):
    losses, ckpt, _ = run_scenario(L.train, name, tmp_path)
    assert losses == pytest.approx(GOLDEN_LOSSES[name], rel=1e-5, abs=1e-7)
    sums = {k: float(v.double().abs().sum()) for k, v in ckpt.items() if "/trainable.safetensors/" in k}
    assert sums == pytest.approx(GOLDEN_CHECKPOINTS[name], rel=1e-5)
