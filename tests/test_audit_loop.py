"""Audit 2026-12 fixes in the training loop and around it: non-finite steps are left out (B8), a broken song.json names
itself (B9), ACE-Step's reference timesteps by default (B17), atomic JSON in the ACE-Step PEFT folder (B18)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import fakes
import pytest
import torch
from safetensors.torch import load_file

from rulzmusic import status as status_mod
from rulzmusic import train as cli
from rulzmusic.core import loop as L
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import FineTuneRun, train


def _strict(text: str):
    def refuse(name):
        raise ValueError(f"non-finite constant {name} in JSON")

    return json.loads(text, parse_constant=refuse)


def _weights(nets):
    return {f"{r}.{k}": v.detach().clone() for r, m in nets.items() for k, v in m.state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


class BadFlowStage(fakes.FakeFlowStage):
    """The fake flow stage whose prediction is non-finite on the micro-batches in `bad` (1-based calls while training;
    `from_call`: that call and every later one)."""

    def __init__(self, bad=(), from_call=None, value=float("inf")):
        super().__init__()
        self.bad, self.from_call, self.value, self.calls = set(bad), from_call, value, 0

    def predict(self, nets, batch, x_t, t):
        out = super().predict(nets, batch, x_t, t)
        if not torch.is_grad_enabled():
            return out
        self.calls += 1
        if self.calls in self.bad or (self.from_call is not None and self.calls >= self.from_call):
            return out * self.value
        return out


# ---------------------------------------------------------------- B8: one bad step
def test_b8_an_inf_step_is_left_out_and_the_run_goes_on(tmp_path):
    stage = BadFlowStage(bad={3})
    cfg = LoopConfig(steps=6, lr=1e-2, batch_size=2, seed=1, timestep_mode="uniform", max_grad_norm=1.0)
    nets = stage.load_trainable(cfg)
    snaps = {}
    writer = status_mod.StatusWriter(tmp_path / "job", "t", cfg.steps, min_interval=0.0, vram=lambda: None)
    skips = []

    def on_skip(step, total):
        skips.append((step, total))
        writer.update(skipped_steps=total)

    result = train(stage, stage.make_items(), cfg, nets=nets, on_step=writer.step, on_skip=on_skip,
                   every_steps=[(1, lambda s: snaps.__setitem__(s, _weights(nets)))])
    assert _same(snaps[3], snaps[2])  # step 3 changed nothing
    assert not _same(snaps[4], snaps[3])  # training went on
    assert all(torch.isfinite(v).all() for v in snaps[6].values())
    assert result.step == 6 and result.skipped_steps == 1 and skips == [(3, 1)]
    assert len(result.losses) == 5 and all(math.isfinite(x) for x in result.losses)
    writer.finish("done")
    data = _strict(writer.path.read_text(encoding="utf-8"))
    assert data["step"] == 6 and data["skipped_steps"] == 1
    assert [s for s, _ in data["losses"]] == [1, 2, 4, 5, 6]
    assert all(math.isfinite(v) for _, v in data["losses"])


def test_b8_a_nan_gradient_with_a_finite_loss_is_caught_without_clipping():
    stage = fakes.FakeFlowStage()
    cfg = LoopConfig(steps=5, lr=1e-2, batch_size=2, seed=1, timestep_mode="uniform", max_grad_norm=0.0)
    nets = stage.load_trainable(cfg)
    calls = {"n": 0}

    def poison(grad):
        calls["n"] += 1
        return grad * float("nan") if calls["n"] == 2 else grad

    nets["net"][0].weight.register_hook(poison)
    snaps = {}
    result = train(stage, stage.make_items(), cfg, nets=nets,
                   every_steps=[(1, lambda s: snaps.__setitem__(s, _weights(nets)))])
    assert result.skipped_steps == 1 and _same(snaps[2], snaps[1])
    assert all(math.isfinite(x) for x in result.losses) and len(result.losses) == 4  # the loss itself was finite
    assert all(torch.isfinite(v).all() for v in _weights(nets).values())


def test_b8_twenty_five_bad_steps_in_a_row_end_the_run_with_a_clean_checkpoint(tmp_path):
    stage = BadFlowStage(from_call=2, value=float("nan"))
    cfg = LoopConfig(steps=100, lr=1e-2, batch_size=2, seed=1, timestep_mode="uniform", max_grad_norm=1.0,
                     output_dir=str(tmp_path))
    nets = stage.load_trainable(cfg)
    snaps, seen = {}, []
    with pytest.raises(RuntimeError, match=r"not finite for 25 steps in a row: the run is diverging\. Try a lower "
                                           r"learning rate"):
        train(stage, stage.make_items(), cfg, nets=nets, on_checkpoint=seen.append,
              every_steps=[(1, lambda s: snaps.__setitem__(s, _weights(nets)))])
    ckpt = tmp_path / "checkpoint-000026"  # step 1 trained, steps 2..26 left out
    assert seen == [ckpt] and (ckpt / "state.json").is_file()
    saved = load_file(str(ckpt / "trainable.safetensors"))
    assert all(torch.isfinite(v).all() for v in saved.values())
    assert all(torch.equal(saved[f"net.{k}"], snaps[1][f"net.{k}"]) for k in ("0.weight", "2.bias"))
    assert max(snaps) == 25  # the 26th step raised before its callbacks


def test_b8_a_finite_step_resets_the_streak():
    bad = set(range(2, 26)) | set(range(27, 40))  # 24 bad, one good, 13 bad: never 25 in a row
    stage = BadFlowStage(bad=bad)
    cfg = LoopConfig(steps=40, lr=1e-3, batch_size=2, seed=1, timestep_mode="uniform")
    result = train(stage, stage.make_items(), cfg)
    assert result.step == 40 and result.skipped_steps == 37


# ---------------------------------------------------------------- B8: the fine-tune path
def _ft_stage(bad=(), from_call=None):
    from test_finetune_core import TwoRootStage, stage_run

    class BadTwoRoot(TwoRootStage):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def predict(self, nets, batch, x_t, t):
            out = super().predict(nets, batch, x_t, t)
            if not torch.is_grad_enabled():
                return out
            self.calls += 1
            if self.calls in bad or (from_call is not None and self.calls >= from_call):
                return out * float("inf")
            return out

    return BadTwoRoot, stage_run


def test_b8_finetune_bad_step_is_left_out(tmp_path, monkeypatch):
    BadTwoRoot, stage_run = _ft_stage(bad={5, 6})  # grad_accum 2: step 3's micro-batches
    import test_finetune_core as tfc

    monkeypatch.setattr(tfc, "TwoRootStage", BadTwoRoot)
    stage, nets, ctl, cfg, ft_steps = stage_run(tmp_path, steps=6)
    skips = []
    res = train(stage, stage.make_items(), cfg, nets=nets, on_skip=lambda s, n: skips.append((s, n)),
                finetune=FineTuneRun(ctl, window_steps=ft_steps))
    assert res.step == 6 and res.skipped_steps == 1 and skips == [(3, 1)]
    assert len(res.losses) == 5 and all(math.isfinite(x) for x in res.losses)
    assert all(torch.isfinite(v).all() for v in _weights(nets).values())


def test_b8_finetune_left_out_step_keeps_coverage_even(tmp_path, monkeypatch):
    """Several windows: a left-out step still uses its window's turn, so saves are not wrongly labelled partial."""
    import test_finetune_core as tfc

    classes = {"bad": _ft_stage(bad={5, 6})[0], "clean": _ft_stage()[0]}  # both built before any patch

    def run(sub):
        monkeypatch.setattr(tfc, "TwoRootStage", classes[sub])
        stage, nets, ctl, cfg, ft_steps = stage_run(tmp_path / sub, budget_weights=300, steps=12, save_every=6)
        assert len(ctl.windows) > 1
        res = train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=ft_steps))
        return res, ctl.progress()

    stage_run = _ft_stage()[1]
    bad_res, bad_prog = run("bad")  # step 3 left out
    clean_res, clean_prog = run("clean")
    assert bad_res.skipped_steps == 1 and clean_res.skipped_steps == 0
    assert bad_prog["slot_steps"] == clean_prog["slot_steps"] and bad_prog["complete"] == clean_prog["complete"]
    assert [s.partial for s in bad_res.finetune_saves] == [s.partial for s in clean_res.finetune_saves]


def test_b8_finetune_streak_ends_the_run_and_keeps_the_delta(tmp_path, monkeypatch):
    BadTwoRoot, stage_run = _ft_stage(from_call=3)  # step 1 trains, every later step is bad
    import test_finetune_core as tfc

    monkeypatch.setattr(tfc, "TwoRootStage", BadTwoRoot)
    stage, nets, ctl, cfg, ft_steps = stage_run(tmp_path, steps=60)
    with pytest.raises(RuntimeError, match="not finite for 25 steps in a row"):
        train(stage, stage.make_items(), cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=ft_steps))
    delta = tmp_path / L.DELTA_FILE
    assert delta.is_file()
    assert all(torch.isfinite(v).all() for v in load_file(str(delta)).values())
    assert all(torch.isfinite(v).all() for v in _weights(nets).values())


# ---------------------------------------------------------------- B8: status.json
def test_b8_status_keeps_non_finite_values_out(tmp_path):
    w = status_mod.StatusWriter(tmp_path / "job", "t", 10, min_interval=0.0, vram=lambda: None)
    w.step(1, 0.5, 1e-4)
    w.step(2, float("inf"), float("nan"))
    assert w.data["step"] == 2 and w.data["loss"] is None and w.data["lr"] is None
    w.step(3, 0.4, 1e-4)
    w.step(4, float("nan"), 1e-4)
    data = _strict(w.path.read_text(encoding="utf-8"))
    assert data["step"] == 4 and data["loss"] is None and data["avg_loss"] == pytest.approx(0.45)
    assert data["losses"] == [[1, 0.5], [3, 0.4]]


class InfCliStage(BadFlowStage):
    """BadFlowStage with test_cli's cache and export (an end-to-end run through rulzmusic.train)."""

    def build_cache(self, item):
        g = torch.Generator().manual_seed(len(item["caption"]) + 7)
        return {"latents": torch.randn(20, self.channels, generator=g), "cond": torch.randn(self.cond_dim, generator=g),
                "song_length": 20}

    def load_trainable(self, cfg):
        self.nets = super().load_trainable(cfg)
        return self.nets

    def export(self, adapters=None, fmt="ace_peft", path=None, **metadata):
        from safetensors.torch import save_file

        save_file({k: v.detach().contiguous() for k, v in self.nets["net"].state_dict().items()}, str(path))


def test_b8_end_to_end_status_json_is_strict_json_with_skipped_steps(tmp_path, caplog):
    from types import SimpleNamespace

    for i in range(2):
        audio = tmp_path / "data" / f"s{i}.wav"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"RIFF fake")
    cfg = cli.RunConfig.from_dict({
        "family": "fake", "dataset": str(tmp_path / "data"), "output_dir": str(tmp_path / "job"), "name": "t",
        "train": {"steps": 6, "lr": 3e-3, "batch_size": 2, "seed": 1, "timestep_mode": "uniform"}})
    family = SimpleNamespace(settings=SimpleNamespace(variant="v1"))
    with caplog.at_level("WARNING"):
        cli.run(cfg, family_factory=lambda c: (family, InfCliStage(bad={3})), job_dir=tmp_path / "job")
    data = _strict((tmp_path / "job" / "status.json").read_text(encoding="utf-8"))
    assert data["state"] == "done" and data["skipped_steps"] == 1
    assert all(math.isfinite(v) for _, v in data["losses"]) and data["loss"] is not None
    assert "Step 3 left out" in caplog.text and "1 step(s) of this run were left out" in caplog.text


# ---------------------------------------------------------------- B9: a broken song.json
@pytest.mark.parametrize("text, msg", [
    ("{bad json", "is not valid JSON"),
    ("[1, 2]", "must hold a JSON object"),
    ('"text"', "must hold a JSON object"),
    ("null", "must hold a JSON object"),
])
def test_b9_a_broken_sidecar_json_names_the_file(tmp_path, text, msg):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    (tmp_path / "song.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=msg) as err:
        cli.read_sidecars(audio)
    assert str(tmp_path / "song.json") in str(err.value) and "Fix or remove it" in str(err.value)


def test_b9_an_empty_sidecar_json_still_reads_as_nothing(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    (tmp_path / "song.json").write_text("", encoding="utf-8")
    assert cli.read_sidecars(audio)["caption"] == ""


# ---------------------------------------------------------------- B17: ACE-Step's reference timesteps by default
def test_b17_acestep15_defaults_to_reference_timesteps():
    base = {"family": "acestep15", "dataset": "d", "output_dir": "o"}
    loop = LoopConfig.from_dict(cli.loop_settings(cli.RunConfig.from_dict(base), None))
    assert loop.timestep_mode == "reference"
    own = cli.RunConfig.from_dict({**base, "train": {"timestep_mode": "uniform"}})
    assert LoopConfig.from_dict(cli.loop_settings(own, None)).timestep_mode == "uniform"  # train: still wins
    assert loop.max_grad_norm == LoopConfig().max_grad_norm and loop.caption_dropout == LoopConfig().caption_dropout


# ---------------------------------------------------------------- B18: atomic JSON in the PEFT folder
@pytest.mark.parametrize("name", ["adapter_config.json", "rulzmusic_adapter.json"])
def test_b18_a_failed_json_write_leaves_the_old_file(tmp_path, monkeypatch, name):
    from test_acestep15_stage import tiny_stage

    stage = tiny_stage(seed=7)
    stage.load_trainable(None)
    folder = tmp_path / "adapter"
    stage.export(fmt="peft_folder", path=folder)
    before = (folder / name).read_bytes()
    real = Path.write_text

    def torn(self, data, *args, **kwargs):
        if self.name.startswith(name):
            real(self, data[: len(data) // 2], *args, **kwargs)
            raise OSError("disk full")
        return real(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", torn)
    with pytest.raises(OSError, match="disk full"):
        stage.export(fmt="peft_folder", path=folder)
    monkeypatch.undo()
    assert (folder / name).read_bytes() == before
    assert not list(folder.glob("*.tmp"))
