"""The loss on held-out songs (0.32.0): it never changes the training, compares like with like, never fails a run, and
the Monitor's card."""
from __future__ import annotations

import json
import logging
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

import fakes
from rulzmusic import heldout, probes, resume
from rulzmusic import train as cli
from rulzmusic.core import losses
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import eval_mode, train, trainable_parameters
from rulzmusic.status import StatusWriter
from rulzmusic.webui import monitor_page, theme
from test_cli import _song
from test_samples import RenderingStage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))

import rulz_agent  # noqa: E402

HELD = ["s1.wav", "s4.wav"]


class Stage(RenderingStage):
    """The CLI fake stage with dropout, so that a training step also draws from torch's global generator, a loss for
    each song that can fail, and different audio lengths."""
    fail_at: tuple = ()  # the calls of predict without gradients that run out of memory

    def __init__(self):
        super().__init__()
        self.gradless = 0

    def build_cache(self, item):
        out = super().build_cache(item)
        if item["caption"] == "broken":
            raise RuntimeError("cannot decode")
        start = int((item.get("trim") or [0])[0])
        return {**out, "latents": out["latents"][start:], "song_length": 20 - start}

    def load_trainable(self, cfg):
        self.nets = super().load_trainable(cfg)
        self.nets["net"].insert(1, torch.nn.Dropout(0.2))
        return self.nets

    def predict(self, nets, batch, x_t, t):
        if not torch.is_grad_enabled():
            self.gradless += 1
            if self.gradless in self.fail_at:
                raise torch.OutOfMemoryError("CUDA out of memory")
            torch.rand(3), np.random.rand(), random.random()  # a model that draws from the global generators
        return super().predict(nets, batch, x_t, t)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No scorer models, and no check left out because a tiny model trains faster than the checks run."""
    monkeypatch.setattr(probes.Scorer, "score_set", lambda self, step, renders: [])
    monkeypatch.setattr(heldout, "MAX_SHARE", 1.0)


@pytest.fixture
def data(tmp_path):
    for i in range(6):
        _song(tmp_path / "data", f"s{i}", caption="x" * (i + 1))
    return tmp_path


def config(root: Path, name="job", steps=12, held=HELD, train=None, **extra) -> dict:
    return {"family": "fake", "dataset": str(root / "data"), "output_dir": str(root / name), "name": name,
            "train": {"steps": steps, "lr": 3e-3, "seed": 3, "timestep_mode": "uniform", "caption_dropout": 0.3,
                      "grad_accum": 2, "save_every": 4, **(train or {})},
            "samples": {"every": 6, "seconds": 1.0, "steps": 2},
            "probes": {"seeds": [42], "held_out": held}, **extra}


def go(cfg: dict, stage=None, stop_at: int | None = None) -> dict:
    """The run of a config: its status file. `stop_at`: the user presses Stop during that step."""
    job = Path(cfg["output_dir"])
    status = StatusWriter(job, job.name, 0, min_interval=0.0)
    real, seen = status.step, []

    def step(n, loss, lr):
        real(n, loss, lr)
        seen.append(loss)
        if n == stop_at:
            (job / "STOP").write_bytes(b"")

    status.step = step
    family = types.SimpleNamespace(settings=types.SimpleNamespace(variant="v1"))
    cli.run(cli.RunConfig.from_dict(cfg), family_factory=lambda c: (family, stage or Stage()), status=status)
    out = json.loads((job / "status.json").read_text(encoding="utf-8"))
    out["every_loss"] = seen
    return out


def state_of(run: Path, step: int | None = None) -> dict:
    folder = run / "checkpoints"
    path = folder / "probes_state.json" if step is None else folder / f"checkpoint-{step:06d}" / "probes_state.json"
    return json.loads(path.read_text(encoding="utf-8"))["held_loss"]


def steps_of(status: dict) -> list[int]:
    return [p[0] for p in status["held_loss"]["points"]]


def assert_same_training(a: Path, b: Path, step: int) -> None:
    """Weights, optimizer, weight average and every random number generator, bit for bit."""
    files = 0
    for path in sorted((a / "checkpoints" / f"checkpoint-{step:06d}").iterdir()):
        other = b / "checkpoints" / path.parent.name / path.name
        if path.suffix == ".safetensors":
            x, y = load_file(str(path)), load_file(str(other))
            assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x), path.name
            files += 1
        elif path.name == "state.json":
            assert path.read_bytes() == other.read_bytes()  # the numpy generator and the optimizer's settings
    assert files >= 3


# ---------------------------------------------------------------- the training stays the same

@pytest.mark.parametrize("extra", [{}, {"ema_decay": 0.8}, {"batch_size": 2, "grad_accum": 3}])
def test_training_is_bit_identical_with_and_without_the_measurement(data, monkeypatch, extra):
    with_it = go(config(data, "with", train=extra))
    assert steps_of(with_it) == [0, 4, 6, 8, 12] and with_it["held_loss"]["songs"] == HELD
    monkeypatch.setattr(heldout, "pick", lambda held_out, earlier: [])
    without = go(config(data, "without", train=extra))
    assert "held_loss" not in without and "held_loss" not in json.dumps(without)
    assert with_it["every_loss"] == without["every_loss"] and with_it["losses"] == without["losses"]
    for step in (4, 6, 8, 12):
        assert_same_training(data / "with", data / "without", step)
    exports = [load_file(str(data / n / f"{n}.safetensors")) for n in ("with", "without")]
    assert all(torch.equal(exports[0][k], exports[1][k]) for k in exports[0])


def test_a_failed_measurement_changes_nothing_either(data, monkeypatch):
    stage = Stage()
    stage.fail_at = (2 * heldout.FLOW_DRAWS + 3,)  # inside the second check
    go(config(data, "with"), stage)
    monkeypatch.setattr(heldout, "pick", lambda held_out, earlier: [])
    go(config(data, "without"))
    assert_same_training(data / "with", data / "without", 12)


def test_a_full_fine_tune_is_bit_identical_too(data, monkeypatch):
    from rulzmusic.core.config import DELTA_FILE
    from test_finetune_integration import TWO_WINDOWS_GB, FtStage

    class FtRender(FtStage):
        render = RenderingStage.render

        def __init__(self):
            super().__init__()
            self.renders = []

    def fine_tune(name):
        return go(config(data, name, steps=60, train={"caption_dropout": 0.0, "save_every": 0},
                         finetune={"enabled": True, "extract_ranks": [2], "window_steps": 25,
                                   "window_gb": TWO_WINDOWS_GB},
                         samples={"every": 0, "seconds": 1.0, "steps": 2}), FtRender())

    with_it = fine_tune("with")
    assert with_it["finetune"]["windows"] == 2 and steps_of(with_it) == [0, 25, 50, 60]
    assert len({loss for _, loss in with_it["held_loss"]["points"]}) == 4
    monkeypatch.setattr(heldout, "pick", lambda held_out, earlier: [])
    without = fine_tune("without")
    assert with_it["every_loss"] == without["every_loss"]
    a, b = (load_file(str(data / n / DELTA_FILE)) for n in ("with", "without"))
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    monkeypatch.undo()
    monkeypatch.setattr(probes.Scorer, "score_set", lambda self, step, renders: [])
    on = go(resume.prepare(resume.find(data / "with"), data / "with-2"), FtRender())
    assert on["held_loss"]["points"][0] == with_it["held_loss"]["points"][0]  # both start at the model itself
    assert "from a delta file" in on["held_loss"]["note"]


@pytest.mark.parametrize("family", ["acestep15", "stableaudio3", "yue2", "heartmula"])
def test_every_familys_training_step_is_bit_identical(family):
    import test_acestep15_adapters
    import test_acestep15_stage
    import test_heartmula
    import test_stableaudio3
    import test_yue2

    def run(measure):
        if family == "acestep15":
            stage = test_acestep15_adapters.make_stage("lora", True, dropout=0.1)
            items = [test_acestep15_stage.cached_item(n, seed=n) for n in (15, 9, 12)]
        elif family == "stableaudio3":
            torch.manual_seed(0)
            stage = test_stableaudio3.make_stage("dora-rows", medium=True, dropout=0.1)[0]
            items = [test_stableaudio3.cached_item(frames=n, seed=n) for n in (30, 120, 40)]
        else:
            made = {"yue2": test_yue2, "heartmula": test_heartmula}[family]
            stage = made.tiny_stage(dropout=0.1)
            items = [stage.build_cache(made.item(s, seed=i)) for i, s in enumerate((0.8, 1.6, 1.2))]
        cfg = LoopConfig(steps=6, lr=1e-2, seed=1, grad_accum=2, ema_decay=0.5,
                         timestep_mode="uniform" if family == "yue2" else "reference")
        torch.manual_seed(5)
        nets = stage.load_trainable(None)
        curve = heldout.HeldOutLoss(stage, {"held.wav": items[2]}, cfg, nets, "cpu", family=family, model={}, every=(2,))
        if measure:
            with eval_mode(nets):
                curve.measure(0)
        every = [(n, lambda step: step in curve.due and curve.measure(step)) for n in curve.every] if measure else []
        got = train(stage, items[:2], cfg, nets=nets, every_steps=every).losses
        assert not curve.note and [p["step"] for p in curve.points] == ([0, 2, 4, 6] if measure else [])
        return got, {k: v.detach().clone() for k, v in trainable_parameters(nets).items()}, torch.get_rng_state()

    (a, weights, rng), (b, plain, plain_rng) = run(True), run(False)
    assert a == b and torch.equal(rng, plain_rng) and all(torch.equal(weights[k], plain[k]) for k in plain)


@pytest.mark.parametrize("ema", [0.0, 0.8])
def test_stop_then_continue_gives_the_curve_and_weights_of_the_whole_run(data, ema):
    whole = go(config(data, "whole", train={"ema_decay": ema}))
    part = go(config(data, "part", train={"ema_decay": ema}), stop_at=7)
    assert part["state"] == "stopped" and steps_of(part) == [0, 4, 6]
    again = go(resume.prepare(resume.find(data / "part"), data / "part-2"))
    assert again["state"] == "done" and again["held_loss"] == whole["held_loss"]
    assert state_of(data / "part-2") == state_of(data / "whole")
    assert_same_training(data / "whole", data / "part-2", 12)


@pytest.mark.parametrize("ema", [0.0, 0.8])
@pytest.mark.parametrize("when", ["in the step", "in the sample set", "in the check"])
def test_a_stop_at_the_step_of_a_check_loses_no_point(data, monkeypatch, ema, when):
    """The checkpoint of that step is saved without its point: the continued run measures it before it trains on."""
    train_cfg = {"ema_decay": ema}
    whole = go(config(data, "whole", train=train_cfg))
    at = 6 if when == "in the sample set" else 8
    if when == "in the step":
        part = go(config(data, "part", train=train_cfg), stop_at=at)
    else:
        def stop():
            (data / "part" / "STOP").write_bytes(b"")

        with monkeypatch.context() as m:
            if when == "in the sample set":
                real = Stage.render
                m.setattr(Stage, "render", lambda self, *a, **kw: (stop() if a[-1] == at else None,
                                                                   real(self, *a, **kw))[1])
            else:
                losses_of, calls = heldout.song_losses, []
                m.setattr(heldout, "song_losses", lambda *a: (calls.append(1), stop() if len(calls) == 7 else None,
                                                              losses_of(*a))[-1])  # the first song of the fourth check
            part = go(config(data, "part", train=train_cfg))
    assert part["state"] == "stopped" and part["step"] == at and at not in steps_of(part)
    again = go(resume.prepare(resume.find(data / "part"), data / "part-2"))
    assert again["state"] == "done" and again["held_loss"] == whole["held_loss"]
    assert state_of(data / "part-2") == state_of(data / "whole")
    assert_same_training(data / "whole", data / "part-2", 12)


# ---------------------------------------------------------------- what is measured

@pytest.mark.parametrize("make", [fakes.FakeFlowStage, fakes.FakeTokenStage, lambda: fakes.FakeTokenStage(codebooks=2)])
def test_the_same_weights_give_the_same_loss_and_better_ones_a_lower_loss(make):
    stage = make()
    items, cfg = stage.make_items(), LoopConfig(steps=120, lr=1e-2, batch_size=4, timestep_mode="uniform",
                                                caption_dropout=0.5)
    nets = stage.load_trainable(None)
    curve = heldout.HeldOutLoss(stage, {"a.wav": items[3], "b.wav": items[4]}, cfg, nets, "cpu", family="fake", model={})
    draws = heldout.FLOW_DRAWS if stage.objective == "flow" else 1
    curve.due = [0, 1, 120]
    with eval_mode(nets):
        curve.measure(0), curve.measure(1)
    train(stage, items[:3], cfg, nets=nets)
    with eval_mode(nets):
        curve.measure(120)
    first, same, trained = curve.points
    assert first["songs"] == same["songs"] and [len(v) for v in first["songs"].values()] == [draws, draws]
    assert len(set(first["songs"]["a.wav"])) == draws  # each draw is another crop, noise and timestep
    assert curve.loss(trained) < curve.loss(first)
    alone = heldout.HeldOutLoss(stage, {"b.wav": items[4]}, cfg, nets, "cpu", family="fake", model={})
    alone.due = [120]
    with eval_mode(nets):
        alone.measure(120)
    assert alone.points[0]["songs"]["b.wav"] == trained["songs"]["b.wav"]  # the draws belong to the song


@pytest.mark.parametrize("other", [{"caption_dropout": 1.0}, {"batch_size": 4}, {"seed": 9}])
def test_the_loss_does_not_depend_on_settings_that_only_steer_the_training(other):
    stage = fakes.FakeFlowStage()
    nets, item = stage.load_trainable(None), stage.make_items(1)[0]
    with eval_mode(nets):
        a, b = (heldout.song_losses(stage, "a.wav", item, 3, LoopConfig(steps=1, **kw), nets, "cpu")
                for kw in ({"caption_dropout": 0.0}, other))
    assert a == b and not any(stage.examples_seen)


def test_a_tiny_yue2_measures_both_losses_and_a_tiny_heartmula_its_own():
    import test_heartmula
    import test_yue2

    cfg = LoopConfig(steps=1, timestep_mode="uniform")
    stage = test_yue2.tiny_stage()
    item = stage.build_cache(test_yue2.item(0.8, seed=1))
    nets = stage.load_trainable(None)

    def measured():
        with eval_mode(nets):
            return heldout.song_losses(stage, "a.wav", item, 2, cfg, nets, "cpu")

    both = measured()
    weight, stage.settings.ar_loss_weight = stage.settings.ar_loss_weight, 0.0
    flow = measured()
    stage.settings.ar_loss_weight = weight
    song = item["tokens"].long()
    ar = float(stage.ar_loss(nets["yue2"], item["prompt_ids"].long(), song).detach())
    assert both == pytest.approx([f + weight * ar for f in flow]) and ar > 1
    # the same number as with gradients, as in a training step
    assert heldout.song_losses(stage, "a.wav", item, 2, cfg, nets, "cpu") == pytest.approx(both, rel=1e-5)

    stage = test_heartmula.tiny_stage(decoder_frames=0.5)
    item = stage.build_cache(test_heartmula.item(1.6, seed=2))
    nets = stage.load_trainable(None)
    first = measured()
    assert first == measured() and all(np.isfinite(first))


@pytest.mark.parametrize("rows", [100, 1024, 1025, 3000])
def test_masked_ce_without_gradients_is_the_same_loss_and_works_in_chunks(rows, monkeypatch):
    g = torch.Generator().manual_seed(rows)
    logits = (4 * torch.randn(1, rows, 257, generator=g)).to(torch.bfloat16)
    mask = torch.rand(1, rows, generator=g) > 0.2
    targets = torch.randint(0, 257, (1, rows), generator=g)
    sizes, real = [], losses._row_ce
    monkeypatch.setattr(losses, "_row_ce", lambda r, t, k: (sizes.append(r.shape[0]), real(r, t, k))[1])
    with torch.no_grad():
        got = losses.masked_ce(logits, targets, mask)
    want = losses.masked_ce(logits.clone().requires_grad_(), targets, mask)
    assert torch.equal(got, want.detach()) and max(sizes) <= losses.CE_CHUNK


# ---------------------------------------------------------------- which songs

def test_held_out_songs_are_encoded_but_never_trained_on(data, monkeypatch):
    seen, real = [], cli.train
    monkeypatch.setattr(cli, "train", lambda stage, items, *a, **kw: (seen.extend(items), real(stage, items, *a, **kw))[1])
    (data / "data" / ".rulz_dataset.json").write_text(json.dumps({"exclude": ["s0.wav", "s4.wav"],
                                                                  "trim": {"s1.wav": [6, None]}}), encoding="utf-8")
    stage = Stage()
    status = go(config(data, held=["s0.wav", "s1.wav", "s4.wav"]), stage)
    assert stage.built == ["s2.wav", "s3.wav", "s5.wav", "s1.wav"]  # no excluded song, the held-out one last
    assert status["held_loss"]["songs"] == ["s1.wav"] and status["encode"] == {"done": 3, "total": 3}
    assert len(seen) == 3 and all(item["song_length"] == 20 for item in seen)
    trimmed = torch.load(next((data / "data" / ".rulz_cache").glob("*/s1.wav-*.pt")), weights_only=True)
    assert trimmed["song_length"] == 14  # its trim applies
    assert state_of(data / "job")["basis"]["songs"] == {"s1.wav": heldout.content_hash(trimmed)}


def test_a_held_out_song_that_cannot_be_encoded_only_warns(data, caplog):
    (data / "data" / "s1.caption.txt").write_text("broken", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        status = go(config(data))
    assert "s1.wav could not be encoded" in caplog.text and "cannot decode" in caplog.text
    assert status["state"] == "done" and status["held_loss"]["songs"] == ["s4.wav"]
    (data / "data" / "s4.caption.txt").write_text("broken", encoding="utf-8")
    status = go(config(data, "none"))
    assert status["state"] == "done" and "held_loss" not in status and status["held_out"] == HELD


def test_an_instrumental_run_leaves_out_a_held_out_song_without_a_stem(data, monkeypatch, caplog):
    from rulzmusic.prep import stems

    for i in range(6):  # s1 has an old stem: it must not be taken
        path = stems.stem_path(data / "data", data / "data" / f"s{i}.wav", "instrumental")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stem")
    monkeypatch.setattr(stems, "stems_current", lambda dataset, audio: Path(audio).stem != "s1")
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        status = go(config(data, model={"audio_source": "instrumental"}))
    assert status["held_loss"]["songs"] == ["s4.wav"] and "their loss is not measured" in caplog.text


def test_which_songs_are_picked():
    held = [f"{c}.wav" for c in "fedcba"]
    assert heldout.pick(held, None) == ["a.wav", "b.wav", "c.wav", "d.wav"] and heldout.pick([], None) == []
    earlier = {"basis": {"songs": {"f.wav": "1", "c.wav": "2"}}}
    assert heldout.pick(held, earlier) == ["c.wav", "f.wav"]  # so the curve goes on when a song was added
    assert heldout.pick(["a.wav", "c.wav"], earlier) == ["a.wav", "c.wav"]
    for junk in ({}, [], "x", {"basis": None}, {"basis": {"songs": 3}}):
        assert heldout.pick(["a.wav"], junk) == ["a.wav"]


def test_runs_without_probes_or_held_out_songs_have_no_curve(data):
    plain = config(data, "plain")
    del plain["probes"]
    for cfg in (plain, config(data, "nothing", held=[])):
        status = go(cfg)
        assert status["state"] == "done" and "held_loss" not in status
        assert "held_out_check" not in status.get("timing", {})


# ---------------------------------------------------------------- failures, stop and cost

@pytest.mark.parametrize("check, kept", [(0, []), (2, [0, 4])])
def test_running_out_of_memory_turns_it_off_and_the_run_goes_on(data, caplog, monkeypatch, check, kept):
    freed = []
    # only the module's own name: others call gc.collect during a run too
    monkeypatch.setattr(heldout, "gc", types.SimpleNamespace(collect=lambda: freed.append(1)))
    stage = Stage()
    one = len(HELD) * heldout.FLOW_DRAWS
    stage.fail_at = (check * one + 3,)
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        status = go(config(data), stage)
    assert status["state"] == "done" and status["step"] == 12 and steps_of(status) == kept and freed == [1]
    assert f"failed at step {(0, 4, 6)[check]}" in status["held_loss"]["note"] and "out of memory" in caplog.text
    assert stage.gradless == check * one + 3  # never tried again
    assert [p["step"] for p in state_of(data / "job", 12)["points"]] == kept


def test_a_failed_measurement_gives_the_gpu_memory_back(monkeypatch):
    stage, freed = fakes.FakeFlowStage(), []
    curve = heldout.HeldOutLoss(stage, {"a.wav": stage.make_items(1)[0]}, LoopConfig(steps=50), {}, "cpu", family="fake",
                                model={})

    def full(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(heldout, "song_losses", full)
    monkeypatch.setattr(heldout, "gc", types.SimpleNamespace(collect=lambda: freed.append("collect")))
    monkeypatch.setattr(heldout, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(
        is_available=lambda: True, empty_cache=lambda: freed.append("empty_cache"))))
    assert curve.measure(0) is None and curve.due == [] and freed == ["collect", "empty_cache"]


def test_a_loss_that_is_not_finite_leaves_only_that_point_out(data, monkeypatch):
    real, calls = heldout.song_losses, []

    def some_nan(*args):
        calls.append(1)
        return [float("nan")] if len(calls) == 3 else real(*args)

    monkeypatch.setattr(heldout, "song_losses", some_nan)
    status = go(config(data))
    assert steps_of(status) == [0, 6, 8, 12] and "NaN" not in (data / "job" / "status.json").read_text(encoding="utf-8")


def test_stop_is_seen_between_songs(data, monkeypatch):
    real, songs = heldout.song_losses, []

    def stop_after_one(stage, song, *args):
        songs.append(song)
        if len(songs) == 3:  # the first song of the second check
            (data / "job" / "STOP").write_bytes(b"")
        return real(stage, song, *args)

    monkeypatch.setattr(heldout, "song_losses", stop_after_one)
    status = go(config(data))
    assert songs == [*HELD, HELD[0]]
    assert status["state"] == "stopped" and status["step"] == 4 and steps_of(status) == [0]


def clocked(steps, forward, step_seconds, monkeypatch, every=(), resumed_at=0, sets_every=0, set_seconds=0.0):
    """The steps measured, and the notes, of a run whose steps and checks take the given seconds."""
    now = [0.0]
    stage = fakes.FakeFlowStage()

    def losses_of(*args):
        now[0] += forward
        return [1.0]

    monkeypatch.setattr(heldout, "song_losses", losses_of)
    curve = heldout.HeldOutLoss(stage, {"a.wav": stage.make_items(1)[0]}, LoopConfig(steps=steps), {}, "cpu",
                                family="fake", model={}, every=every, sets_every=sets_every, clock=lambda: now[0])
    def a_set():
        now[0] += set_seconds
        curve.set_took(set_seconds)

    if not resumed_at:
        if set_seconds:
            a_set()
        curve.measure(0)
    now[0] += 1000  # the load and a render before the training
    curve.begin(resumed_at)
    if resumed_at in curve.due:
        curve.measure(resumed_at)
    for step in range(resumed_at + 1, steps + 1):
        now[0] += step_seconds
        if sets_every and step % sets_every == 0:
            a_set()
        if step in curve.due:
            assert curve.measure(step) == pytest.approx(forward)
    return [p["step"] for p in curve.points]


def test_the_checks_are_halved_when_they_take_too_much_of_the_run(monkeypatch, caplog):
    monkeypatch.setattr(heldout, "MAX_SHARE", 0.10)
    every_25 = list(range(0, 301, 25))
    assert clocked(300, 1.0, 1.0, monkeypatch) == every_25  # 12 s of 300
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        got = clocked(300, 4.0, 1.0, monkeypatch)  # 48 s of 348: 14%, then 10%
    assert got == [0, 25, 50, 100, 150, 200, 250, 300] and caplog.text.count("every second one") == 1
    got = clocked(300, 100.0, 1.0, monkeypatch)
    assert got[-1] == 300 and len(got) <= 6  # halved again at the next checks, the last step always stays
    assert clocked(1000, 1.0, 1.0, monkeypatch, every=(0, 250)) == list(range(0, 1001, 50))
    assert clocked(120, 0.0, 1.0, monkeypatch, every=(40,)) == [0, 25, 40, 50, 75, 80, 100, 120]
    assert clocked(300, 5.0, 1.0, monkeypatch, resumed_at=200) == [200, 225, 250, 300]  # only its own steps count


def test_the_sample_sets_still_to_come_count_as_part_of_the_run(monkeypatch, caplog):
    monkeypatch.setattr(heldout, "MAX_SHARE", 0.10)
    every_25, every_50 = list(range(0, 301, 25)), list(range(0, 1001, 50))
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        # 42 s of 582 (7%) and 80 s of 1380 (6%), though the first check alone looks like more than 10% of the steps
        assert clocked(300, 3.5, 1.0, monkeypatch, sets_every=75, set_seconds=60.0) == every_25
        assert clocked(1000, 4.0, 0.5, monkeypatch, sets_every=250, set_seconds=200.0) == every_50
    assert "every second one" not in caplog.text
    # short sets do not hide checks that are too slow
    assert len(clocked(300, 8.0, 1.0, monkeypatch, sets_every=75, set_seconds=10.0)) <= 7
    # a continued run knows no set before its first one: checks left out until then come back
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        got = clocked(1000, 4.0, 0.5, monkeypatch, sets_every=250, set_seconds=200.0, resumed_at=100)
    assert got == [s for s in every_50 if s >= 100 and s != 250]
    assert "every second one" in caplog.text and "all the checks after all" in caplog.text


def test_a_run_tells_the_curve_what_its_sample_sets_took(data, monkeypatch):
    took, sets = [], []
    real = heldout.HeldOutLoss.set_took
    monkeypatch.setattr(heldout.HeldOutLoss, "set_took",
                        lambda self, s: (took.append(s), sets.append(sorted(self.sets)), real(self, s))[-1])
    go(config(data))
    assert len(took) == 3 and min(took) > 0 and sets[0] == [6, 12]  # the sets of steps 0, 6 and 12


def test_the_seconds_of_a_check_are_recorded_and_not_counted_as_step_time(data, tmp_path):
    status = go(config(data))
    assert status["timing"]["held_out_check"] > 0
    now = [0.0]
    w = StatusWriter(tmp_path / "w", "w", 60, clock=lambda: now[0], vram=lambda: None, min_interval=0.0)
    w.set_state("training")
    for step in range(1, 41):
        now[0] += 1.0
        w.step(step, 1.0, 1e-4)
        if step == 39:
            w.pause_steps()
            now[0] += 500.0
            w.timed("held_out_check", 500.0)
    assert w.data["eta_seconds"] == 20 and w._timing_out() == {"micro_batch": 1.0, "held_out_check": 500.0}


# ---------------------------------------------------------------- a continued run

def carry_on(data, change=None, edit=None, **kw) -> dict:
    """Stop a run at step 7, change something, and continue it."""
    go(config(data, "part"), stop_at=7)
    cfg = resume.prepare(resume.find(data / "part"), data / "part-2", **kw)
    if change:
        change(cfg)
    if edit:
        edit(data / "data")
    return go(cfg)


@pytest.mark.parametrize("kw, change", [
    ({}, None), ({"steps": 20, "lr": 1e-3, "scheduler": "linear"}, None),
    ({"hf_cache_dir": "/elsewhere"}, None),
    ({}, lambda cfg: cfg["probes"].update(held_out=[*HELD, "s0.wav"])),  # one more is held out: the same are measured
    ({}, lambda cfg: cfg["train"].update(seed=9, grad_accum=1))])
def test_a_continued_run_keeps_a_curve_that_still_compares(data, kw, change):
    status = carry_on(data, change, **kw)
    old = state_of(data / "part", 7)["points"]
    assert [p["step"] for p in old] == [0, 4, 6] and state_of(data / "part-2")["points"][:3] == old
    assert steps_of(status)[:4] == [0, 4, 6, 8] and "note" not in status["held_loss"]
    assert status["held_loss"]["songs"] == HELD


@pytest.mark.parametrize("change, edit", [
    (lambda cfg: cfg["train"].update(timestep_shift=3.0), None),
    (lambda cfg: cfg["train"].update(ema_decay=0.5), None),  # the average is measured then, not the raw weights
    (lambda cfg: cfg.update(model={"max_seconds": 1}), None),
    (None, lambda d: (d / "s1.caption.txt").write_text("another caption", encoding="utf-8")),
    (None, lambda d: (d / "s4.wav").unlink()),
    (None, lambda d: (d / ".rulz_dataset.json").write_text(json.dumps({"trim": {"s1.wav": [6, None]}}), "utf-8"))])
def test_a_continued_run_starts_a_new_curve_when_something_that_counts_changed(data, change, edit):
    status = carry_on(data, change, edit)
    assert steps_of(status) == [0, 8, 12] and "starts again" in status["held_loss"]["note"]
    # its step 0 is the untrained model, not the checkpoint: a run from scratch with these songs and settings agrees
    cfg = json.loads((data / "part-2" / "run_config.json").read_text(encoding="utf-8"))
    cfg.update(output_dir=str(data / "fresh"), resume_from=None)
    assert go(cfg)["held_loss"]["points"][0] == status["held_loss"]["points"][0]


@pytest.mark.parametrize("points", [None, 3, [3], [{"step": 4}], [{"step": 4, "songs": {}}],
                                    [{"step": 4, "songs": {"a.wav": ["x"]}}], [{"step": 4, "songs": {"a.wav": [None]}}]])
def test_a_damaged_earlier_curve_is_left_behind(points):
    stage = fakes.FakeFlowStage()
    made = [stage, {"a.wav": stage.make_items(1)[0]}, LoopConfig(steps=50), {}, "cpu"]
    basis = heldout.HeldOutLoss(*made, family="fake", model={}).basis
    curve = heldout.HeldOutLoss(*made, family="fake", model={}, continued=True, earlier={"basis": basis, "points": points})
    assert curve.points == [] and curve.note and curve.due == [0, 25, 50]


def test_a_run_from_before_this_release_starts_its_curve_when_continued(data):
    def forget(cfg):
        path = Path(cfg["resume_from"]) / "probes_state.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        del state["held_loss"]
        path.write_text(json.dumps(state), encoding="utf-8")

    status = carry_on(data, forget)
    assert steps_of(status) == [0, 8, 12] and "has no held-out loss" in status["held_loss"]["note"]


def test_the_checkpoint_of_a_measured_step_has_that_point(data):
    go(config(data))
    for step, points in ((4, [0, 4]), (6, [0, 4, 6]), (12, [0, 4, 6, 8, 12])):
        assert [p["step"] for p in state_of(data / "job", step)["points"]] == points


def test_the_content_hash_ignores_where_and_when_but_not_what():
    item = {"latents": torch.arange(6.0).view(2, 3).to(torch.bfloat16), "mask": torch.tensor([True, False]), "n": 2,
            "states": [torch.zeros(0), torch.ones(2)], "item_key": "a"}
    same = heldout.content_hash(item)
    assert heldout.content_hash({**item, "item_key": "b"}) == same
    assert heldout.content_hash(dict(reversed(item.items()))) == same
    for change in ({"n": 3}, {"latents": item["latents"].T}, {"mask": torch.tensor([True, True])},
                   {"states": [torch.ones(2)]}):
        assert heldout.content_hash({**item, **change}) != same


# ---------------------------------------------------------------- what is shown

def test_the_short_status_line_of_an_instance_leaves_the_curve_out(data):
    status = go(config(data))
    brief = rulz_agent.status_brief(status)
    assert "held_loss" not in brief and "s1.wav" not in json.dumps(brief)


def test_the_chart_looks_like_the_loss_chart_with_symbols():
    points = [[0, 1.5], [25, 1.2]]
    got, loss = (f(points, theme.PALETTE["dark"]) for f in (monitor_page.held_loss_chart_options,
                                                            monitor_page.chart_options))
    assert got["series"][0].pop("showSymbol") is True and loss["series"][0].pop("showSymbol") is False and got == loss


pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from rulzmusic.webui import state  # noqa: E402
from test_resume import app, anyio_backend  # noqa: E402, F401
from test_webui_pages import simulate, wait_until  # noqa: E402


def card_shown(user) -> bool:
    try:
        return bool(user.find(marker="held-loss-card").elements)
    except AssertionError:
        return False


@pytest.mark.anyio
async def test_the_monitors_card(tmp_path, app):  # noqa: F811
    base = {"state": "done", "step": 50, "steps": 50, "losses": [[1, 1.0], [50, 0.5]], "started": 1.0, "updated": 2.0}
    runs = {"old": base, "new": {**base, "held_loss": {"songs": ["a.wav", "b.wav"], "points": [[0, 1.5], [25, 1.2]],
                                                       "note": "The curve starts again."}},
            "failed": {**base, "held_loss": {"songs": ["a.wav"], "points": [], "note": "The measurement failed."}},
            "junk": {**base, "held_loss": ["x"]}}
    for name, status in runs.items():
        (tmp_path / "out" / name).mkdir(parents=True)
        (tmp_path / "out" / name / "status.json").write_text(json.dumps(status), encoding="utf-8")
    app.monitor_job = str(tmp_path / "out" / "new")
    async with simulate() as user:
        await user.open("/monitor")
        assert await wait_until(lambda: card_shown(user))
        await user.should_see(monitor_page.HELD_LOSS_HINT)
        await user.should_see("Measured on: a.wav, b.wav")
        await user.should_see("The curve starts again.")
        assert [[0, 1.5], [25, 1.2]] in [c.options["series"][0]["data"] for c in user.find(kind=ui.echart).elements]
        for name, shown in (("old", False), ("failed", True), ("junk", False), ("new", True)):
            app.monitor_job = str(tmp_path / "out" / name)
            assert await wait_until(lambda: card_shown(user) is shown), name
        assert state.get() is app
