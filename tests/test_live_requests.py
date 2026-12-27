"""Save now and Sample now (livereq.py): what a button asks of a run while it trains is done once, after the current
optimizer step, through the code of the scheduled rounds, and the training itself does not notice."""
import dataclasses
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs
from rulztrainer import livereq
from rulztrainer import trainer as T
from rulztrainer.race_parallel import RaceParallelMixin
from test_run_safety import _go, _job, _meta, _status, rig  # noqa: F401  (rig: the fixture)


def _names(cfg, folder: str = "", pattern: str = "*.safetensors") -> list[str]:
    return sorted(p.name for p in (_job(cfg) / folder).glob(pattern))


@pytest.fixture
def press(monkeypatch):
    """press[step] = "save", "sample", ... : the button is pressed while that step trains (the file is there when the
    trainer looks after it). Also keeps what the status offered at each step."""
    at, real = {}, T.Status.update
    at["offered"] = {}

    def update(self, **kw):
        if "losses" in kw:  # the loop's own line after an optimizer step
            step = kw["race_step"] if "race_step" in kw else kw["step"]
            at["offered"][step] = self.data.get("requests")
            for what in at.pop(step, ()):
                livereq.ask(self.path.parent, what)
        return real(self, **kw)

    monkeypatch.setattr(T.Status, "update", update)
    return at


def _noisy_samples(monkeypatch, drawn):
    """A sampler that draws from every global random stream, as a model with a stray torch.randn would."""
    def sample(*a, **k):
        value = (float(torch.rand(1)), random.random(), float(np.random.rand()))
        drawn.append(value)
        return torch.zeros(1, 128, 4, 4)

    monkeypatch.setattr(archs.arch_by_name("moss_image"), "sample", sample)


# ---------------------------------------------------------------- in a whole run


def test_a_save_and_samples_asked_for_come_after_that_step_once(rig, press):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat", "a dog"], False
    press[2], press[4] = ("save", "sample"), ("save",)
    _go(cfg)
    assert _names(cfg) == ["job.safetensors", "job_000002.safetensors", "job_000004.safetensors"]
    assert _names(cfg, "samples", "*.png") == ["step000002_0.png", "step000002_1.png", "step000006_0.png",
                                              "step000006_1.png"]
    st = _status(cfg)
    assert [Path(p).name for p in st["samples"]] == ["step000006_0.png", "step000006_1.png", "step000002_0.png",
                                                     "step000002_1.png"]
    assert [Path(p).name for p in st["saved"]] == ["job_000002.safetensors", "job_000004.safetensors",
                                                   "job.safetensors"]
    assert _meta(_job(cfg) / "job_000002.safetensors")["ss_steps"] == "2"
    assert not list(_job(cfg).glob("*_NOW"))
    assert set(press["offered"]) == set(range(1, 7))
    assert all(v == {"save": "", "sample": ""} for v in press["offered"].values())
    assert st["stage"] == "finished" and st["requests"] is None  # not offered any more: the last step is done


def test_the_run_trains_the_same_with_and_without_the_requests(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    cfg.lora_dropout = 0.3  # (draws from the global stream at every step)
    cfg.lora_ema = 0.9  # (the average is put in the model for the save and the samples, and taken out again)
    cfg.caption_dropout = 0.5
    drawn, batches = [], []
    _noisy_samples(monkeypatch, drawn)
    from rulztrainer import dataset as D

    real = D.load_batch

    def load_batch(batch, *a, **k):
        batches.append([it.key for it in batch])
        return real(batch, *a, **k)

    monkeypatch.setattr(D, "load_batch", load_batch)
    if hasattr(T, "load_batch"):
        monkeypatch.setattr(T, "load_batch", load_batch)
    runs = {}
    for name in ("plain", "asked"):
        run = dataclasses.replace(cfg, job_name=name, output_dir=str(Path(cfg.output_dir) / name))
        for seed in (torch.manual_seed, random.seed, np.random.seed):
            seed(5)
        if name == "asked":
            press[1], press[3], press[4] = ("sample",), ("save", "sample"), ("save",)
        batches.clear()
        _go(run)
        state = (torch.random.get_rng_state().tolist(), random.getstate())
        runs[name] = (_status(run)["losses"], load_file(str(_job(run) / f"{name}.safetensors")), list(batches), state)
        assert len(drawn) == {"plain": 1, "asked": 1 + 3}[name]  # (the final samples; and two rounds asked for)
    a, b = runs["plain"], runs["asked"]
    assert len(a[0]) == 6 and a[0] == b[0] and a[2] == b[2] and a[3] == b[3]
    assert a[1].keys() == b[1].keys() and all(torch.equal(a[1][k], b[1][k]) for k in a[1])
    assert any(v.abs().sum() > 0 for v in a[1].values())


def test_one_that_falls_on_a_scheduled_step_is_that_one(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    cfg.save_every = cfg.sample_every = 2
    rounds, saves = [], []
    real_round, real_save = T.Trainer._sample_round, T.Trainer.save
    monkeypatch.setattr(T.Trainer, "_sample_round", lambda self, m, s: rounds.append(s) or real_round(self, m, s))
    monkeypatch.setattr(T.Trainer, "save", lambda self, inj, s, final=False: saves.append(s) or
                        real_save(self, inj, s, final=final))
    press[2], press[3] = ("save", "sample"), ("save", "sample")
    _go(cfg)
    assert rounds == [2, 3, 4] and saves == [2, 3, 4, 6]
    assert not list(_job(cfg).glob("*_NOW"))


def test_a_save_asked_for_counts_for_the_limit_on_kept_checkpoints(rig, press):
    cfg, _, _ = rig
    cfg.save_every, cfg.keep_checkpoints = 2, 2
    press[3], press[5] = ("save",), ("save",)
    _go(cfg)
    assert _names(cfg) == ["job.safetensors", "job_000004.safetensors", "job_000005.safetensors"]


def test_a_run_without_sample_prompts_says_so_and_renders_nothing(rig, press):
    cfg, _, _ = rig
    press[2] = ("sample",)
    _go(cfg)
    assert press["offered"][2] == {"save": "", "sample": livereq.NO_PROMPTS}
    assert not (_job(cfg) / "samples").exists() and not list(_job(cfg).glob("*_NOW"))
    assert livereq.NO_PROMPTS in (_job(cfg) / "train.log").read_text(encoding="utf-8")


def test_one_asked_of_an_earlier_run_is_gone_when_the_next_one_starts(rig):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    _job(cfg).mkdir(parents=True)
    for what in livereq.FILES:
        livereq.ask(_job(cfg), what)
    _go(cfg)
    assert _names(cfg) == ["job.safetensors"] and _names(cfg, "samples", "*.png") == ["step000006_0.png"]


def test_one_asked_after_the_last_step_or_with_a_stop_leaves_it_to_the_final_ones(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    press[6] = ("save", "sample")
    _go(cfg)
    assert _names(cfg) == ["job.safetensors"] and _names(cfg, "samples", "*.png") == ["step000006_0.png"]
    assert not list(_job(cfg).glob("*_NOW"))
    again = dataclasses.replace(cfg, job_name="stopped")
    real = T.Trainer._take_requests

    def stop_too(self, more):
        if self.status.data["step"] == 3:
            livereq.ask(self.job_dir, "save")
            livereq.ask(self.job_dir, "sample")
            self.stop_file.touch()
        return real(self, more)

    monkeypatch.setattr(T.Trainer, "_take_requests", stop_too)
    _go(again)
    assert _names(again) == ["stopped.safetensors"] and _names(again, "samples", "*.png") == ["step000003_0.png"]
    assert not list(_job(again).glob("*_NOW"))


def test_a_failed_one_does_not_end_the_run_or_come_back(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    press[2] = ("save", "sample")
    real, tries = T.Trainer.save, []

    def save(self, injected, step, final=False):
        tries.append(step)
        if not final:
            raise OSError(28, "No space left on device")
        return real(self, injected, step, final=final)

    monkeypatch.setattr(T.Trainer, "save", save)
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["step"] == 6 and tries == [2, 6]
    assert "The save at step 2" in st["side_job_error"]
    assert "step000002_0.png" in _names(cfg, "samples", "*.png")  # the samples did not wait for the save


def test_with_gradient_accumulation_it_comes_after_the_whole_step(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.gradient_accumulation, cfg.steps = 3, 4
    backwards, at_save = [0], []
    real_loss, real_save = T.elementwise_loss, T.Trainer.save

    def loss(*a, **k):
        backwards[0] += 1
        if backwards[0] == 4:  # the second step's first batch: pressed in the middle of the step
            livereq.ask(_job(cfg), "save")
        return real_loss(*a, **k)

    monkeypatch.setattr(T, "elementwise_loss", loss)
    monkeypatch.setattr(T.Trainer, "save", lambda self, inj, s, final=False: at_save.append((s, backwards[0])) or
                        real_save(self, inj, s, final=final))
    _go(cfg)
    assert at_save == [(2, 6), (4, 12)]


def test_a_race_saves_and_samples_the_configuration_training_now(rig, press, monkeypatch):
    cfg, _, scores = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat"], False
    cfg.race, cfg.race_configs = True, [{"name": "a"}, {"name": "b", "learning_rate": 5e-4}]
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)  # (no face libraries here)
    cfg.face_refs, cfg.probe_every, cfg.probe_face_prompt = ["ref.png"], 3, "a face"
    cfg.probe_at_start, cfg.likeness_patience, cfg.multi_gpu = False, 0, "off"
    scores.update({3: (50.0, None), 6: (60.0, None)})
    press[1] = ("save", "sample")
    _go(cfg)
    assert "job_a_000001.safetensors" in _names(cfg) and "a_step000001_0.png" in _names(cfg, "samples", "*.png")
    assert "job_b_000001.safetensors" not in _names(cfg)


def test_a_full_fine_tune_saves_at_the_end_of_its_cycle(rig, press, monkeypatch):
    from test_adafactor_backward import _finetune

    cfg, _, _ = rig
    run = _finetune(cfg, None, "tune", max_grad_norm=0.0, steps=8)
    saves, real = [], T.Trainer.save
    monkeypatch.setattr(T.Trainer, "save", lambda self, inj, s, final=False: saves.append((s, final)) or
                        real(self, inj, s, final=final))
    press[1] = ("save",)
    tr = _go(run)
    cycle = tr.ft_rotate_steps * len(tr.ft.windows)
    assert 1 < cycle < run.steps  # (a cycle of several steps that ends before the run does)
    assert saves == [(cycle, False), (run.steps, True)] and tr.ft_pending_save is False


def _race(cfg, monkeypatch, **kw):
    """The run as a race of two, probed every second step (no face libraries here: the rig's scores)."""
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    return dataclasses.replace(cfg, race=True, race_configs=[{"name": "a"}, {"name": "b", "learning_rate": 5e-4}],
                               sample_prompts=["a cat"], sample_before_training=False, face_refs=["ref.png"],
                               probe_every=2, probe_face_prompt="a face", probe_at_start=False, likeness_patience=0,
                               **{"multi_gpu": "off", **kw})


def test_a_relay_that_waits_for_your_pick_offers_neither(rig, press, monkeypatch):
    """It trains no steps while it waits, so what is asked then would come one step after the pick."""
    cfg, _, scores = rig
    cfg = _race(cfg, monkeypatch, race_follow=True, race_pick=True, race_pick_minutes=0)
    scores.update({2: (50.0, None), 4: (55.0, None), 6: (60.0, None)})
    waiting, real = [], T.time.sleep

    def sleep(seconds):
        if seconds != 2.0:  # (not the wait for the pick)
            return real(seconds)
        waiting.append([livereq.refusal(_status(cfg), what) for what in livereq.FILES])
        (_job(cfg) / "RACE_PICK").write_text("a\n", encoding="utf-8")

    monkeypatch.setattr(T.time, "sleep", sleep)
    _go(cfg)
    assert waiting == [["The race waits for your pick."] * 2] * 3  # (after each round, the last one too)
    assert press["offered"][3] == press["offered"][5] == {"save": "", "sample": ""}  # (the steps after a pick)
    assert _status(cfg)["requests"] is None


def test_a_relay_stopped_after_the_hand_over_samples_the_weights_it_saves(rig, press, monkeypatch):
    """Everyone took over b's LoRA at an unchanged step, so a's round of that step shows weights that are gone."""
    cfg, _, _ = rig
    cfg = _race(cfg, monkeypatch, race_follow=True, race_pick=True, race_pick_minutes=0)
    monkeypatch.setattr(T.Trainer, "_run_probe", lambda self, model, at, o, s, inj: self._probe_finish(
        at, 60.0 if self.race.active.name == "b" else 40.0, None, [], None, "0s", o, s, inj))
    seen, real, sleep = [], T.Trainer.sample_images, T.time.sleep

    def weights(tr):
        return {n: {k: p.detach().clone() for k, p in m.adapter_params().items()} for n, m in tr.injected.items()}

    monkeypatch.setattr(T.Trainer, "sample_images", lambda self, m, s: (seen.append(weights(self)), real(self, m, s))[1])
    monkeypatch.setattr(T.time, "sleep",  # Stop, during the wait for the pick
                        lambda x: (_job(cfg) / "STOP").touch() if x == 2.0 else sleep(x))
    press[2] = ("sample",)  # (a's last step of the round)
    end = weights(_go(cfg))
    assert len(seen) == 2 and all(torch.equal(p, seen[-1][n][k]) for n, m in end.items() for k, p in m.items())


def test_a_race_side_by_side_stopped_undecided_promises_no_samples(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg = _race(cfg, monkeypatch, race_parallel=True, multi_gpu="data_parallel", devices="cpu,cpu")
    press[1], real = ("save", "sample"), T.Trainer._take_requests
    monkeypatch.setattr(T.Trainer, "_take_requests",  # Stop, right after the two
                        lambda self, more: self.stop_file.touch() or real(self, more))
    _go(cfg)
    log = (_job(cfg) / "train.log").read_text(encoding="utf-8")
    assert _names(cfg) == ["job_a.safetensors", "job_b.safetensors"] and not (_job(cfg) / "samples").exists()
    assert "Save now came after the last step: the final save is next" in log
    assert "the final samples come next" not in log
    assert "Sample now came too late: a race side by side stopped before it is decided renders no final samples" in log
    assert not list(_job(cfg).glob("*_NOW"))


# ---------------------------------------------------------------- the training state of a save asked for


def _states(cfg) -> list[int]:
    return sorted(int(p.name[6:]) for p in _job(cfg).glob("state_*") if (p / "train_state.pt").is_file())


def test_a_save_asked_for_writes_the_training_state_of_a_scheduled_one(rig, press, monkeypatch):
    """save_state_every 0 is a state with each LoRA save, so with the one the button asks for too: the same weights,
    optimizer and random streams (not those the samples of that step drew from)."""
    cfg, _, _ = rig
    cfg.save_state, cfg.keep_states = True, 0
    cfg.sample_prompts, cfg.sample_before_training, cfg.lora_dropout = ["a cat"], False, 0.3
    _noisy_samples(monkeypatch, [])
    kept = {}
    for name, every in (("scheduled", 3), ("asked", 0)):
        run = dataclasses.replace(cfg, job_name=name, save_every=every)
        if name == "asked":
            press[3] = ("save", "sample")
        for seed in (torch.manual_seed, random.seed, np.random.seed):
            seed(5)
        _go(run)
        assert _states(run) == [3, 6]
        assert [Path(p).name for p in _status(run)["states"]] == ["state_000003", "state_000006"]
        folder = _job(run) / "state_000003"
        kept[name] = (load_file(str(folder / "lora.safetensors")),
                      torch.load(folder / "train_state.pt", weights_only=False), folder)
    (a, sa, _), (b, sb, folder) = kept["scheduled"], kept["asked"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert sa["step"] == sb["step"] == 3 and sa["py_rng"] == sb["py_rng"]
    assert torch.equal(sa["torch_rng"], sb["torch_rng"]) and torch.equal(sa["torch_gen"], sb["torch_gen"])
    for i, slot in sa["optimizer"]["state"].items():
        assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(sb["optimizer"]["state"][i][k]))
                   for k, v in slot.items())
    _go(dataclasses.replace(cfg, job_name="on", resume_state=str(folder)))
    assert _status(dataclasses.replace(cfg, job_name="on"))["step"] == 6


def test_the_state_of_a_save_asked_for_counts_for_the_limit_on_kept_states(rig, press):
    cfg, _, _ = rig
    cfg.save_state, cfg.keep_states, cfg.steps = True, 1, 8
    seen, real = [], T.Trainer.save_state
    with pytest.MonkeyPatch.context() as m:
        m.setattr(T.Trainer, "save_state", lambda self, step, *a: (real(self, step, *a), seen.append(
            (step, _states(cfg))))[0])
        press[3], press[5] = ("save",), ("save",)
        _go(cfg)
    assert seen == [(3, [3]), (5, [5]), (8, [8])]  # (no scheduled saves in this run: only the ones asked for)
    assert _status(cfg)["stage"] == "finished"


def test_a_save_asked_for_writes_no_state_where_a_scheduled_one_would_not(rig, press, monkeypatch):
    cfg, _, scores = rig
    cfg.save_every, cfg.keep_states = 2, 0
    press[3] = ("save",)
    _go(cfg)  # save_state off
    assert _states(cfg) == [] and "job_000003.safetensors" in _names(cfg)
    own = dataclasses.replace(cfg, job_name="own", save_state=True, save_state_every=4)  # an interval of their own
    press[3] = ("save",)
    _go(own)
    assert _states(own) == [4, 6] and "own_000003.safetensors" in _names(own)
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    race = dataclasses.replace(cfg, job_name="race", save_state=True, race=True, face_refs=["ref.png"], probe_every=3,
                               race_configs=[{"name": "a"}, {"name": "b", "learning_rate": 5e-4}],
                               probe_face_prompt="a face", probe_at_start=False, likeness_patience=0, multi_gpu="off")
    scores.update({3: (50.0, None), 6: (60.0, None)})
    press[1] = ("save",)
    _go(race)
    assert "race_a_000001.safetensors" in _names(race) and _states(race) == []


def test_a_state_that_cannot_be_written_does_not_end_the_run(rig, press, monkeypatch):
    cfg, _, _ = rig
    cfg.save_state = True
    press[3] = ("save",)
    real = T.Trainer.save_state

    def save_state(self, step, *a):
        if step == 3:
            raise OSError(28, "No space left on device")
        return real(self, step, *a)

    monkeypatch.setattr(T.Trainer, "save_state", save_state)
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and _states(cfg) == [6] and "job_000003.safetensors" in _names(cfg)
    assert "The training state at step 3" in st["side_job_error"]


# ---------------------------------------------------------------- the final samples after a round of the same step


class _Scorer:
    """A face scorer that counts: the picture's own number as its score."""

    def __init__(self):
        self.read = []

    def score(self, image, step=0, prompt_index=0, gold=False, qc=False):
        from rulztrainer.facesim import FaceScore

        self.read.append(Path(image).name)
        return FaceScore(step, str(image), prompt_index, 1, 0.5, 50.0 + prompt_index, "ref")


@pytest.fixture
def stopping(rig, press, monkeypatch):
    """A run of two sample prompts with likeness scores, stopped while the round of step 3 renders: the final samples
    come at that step too. Returns (cfg, the scorer, the seeds rendered)."""
    from rulztrainer import facesim

    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_before_training = ["a cat", "a dog"], False
    scorer, rendered = _Scorer(), []
    cfg.face_refs = ["ref.png"]
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    monkeypatch.setattr(T.Trainer, "_make_face_scorer", lambda self: scorer)
    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    real = T.Trainer._sample_round

    def sample_round(self, model, step):
        self.stop_file.touch()  # Stop is pressed while they render
        return real(self, model, step)

    monkeypatch.setattr(T.Trainer, "_sample_round", sample_round)

    def sample(*a, **k):
        rendered.append(1)
        return torch.zeros(1, 128, 4, 4)

    monkeypatch.setattr(archs.arch_by_name("moss_image"), "sample", sample)
    return cfg, scorer, rendered


def _sampled(cfg) -> tuple[list[str], list[str]]:
    st = _status(cfg)
    assert st["stage"] == "finished" and st["done"] is True and st["step"] == 3
    return [Path(p).name for p in st["samples"]], [Path(s["image"]).name for s in st["face_scores"]]


@pytest.mark.parametrize("scheduled", [False, True])
def test_the_samples_of_the_step_the_run_stops_at_are_not_rendered_again(stopping, press, scheduled):
    cfg, scorer, rendered = stopping
    if scheduled:
        cfg.sample_every = 3
    else:
        press[3] = ("sample",)
    _go(cfg)
    names = ["step000003_0.png", "step000003_1.png"]
    assert _sampled(cfg) == (names, names) and len(rendered) == 2 and scorer.read == names
    assert "job.safetensors" in _names(cfg)
    assert "already" in (_job(cfg) / "train.log").read_text(encoding="utf-8")


def test_a_round_that_lost_a_picture_is_made_whole_at_the_end_and_listed_once(stopping, press, monkeypatch):
    cfg, scorer, rendered = stopping
    press[3] = ("sample",)

    def sample(*a, **k):
        rendered.append(1)
        if len(rendered) == 2:
            raise ValueError("lost")
        return torch.zeros(1, 128, 4, 4)

    monkeypatch.setattr(archs.arch_by_name("moss_image"), "sample", sample)
    _go(cfg)
    names = ["step000003_0.png", "step000003_1.png"]
    assert _sampled(cfg) == (names, names) and len(rendered) == 4


def test_the_samples_are_made_again_when_a_pull_moved_the_weights_since(stopping, press, rig, monkeypatch):
    """Keel's lookahead pulls the weights back at a probe, which comes after the samples of its step."""
    cfg, scorer, rendered = stopping
    cfg.sample_every, cfg.optimizer, cfg.automagic_min_lr, cfg.automagic_max_lr = 3, "keel5", 1e-6, 1e-2
    cfg.keel_lookahead, cfg.keel_lookahead_grace = True, 0
    cfg.probe_every, cfg.probe_face_prompt, cfg.probe_at_start = 1, "a face", False
    cfg.likeness_normalize, cfg.probe_ema, cfg.likeness_patience = False, 0.0, 0
    rig[2].update({1: (50.0, None), 2: (60.0, None), 3: (20.0, None)})  # the last one is worse: a pull
    tr = _go(cfg)
    assert tr.la_pulls == 1
    names = ["step000003_0.png", "step000003_1.png"]
    assert _sampled(cfg) == (names, names) and len(rendered) == 4


def test_a_full_fine_tune_makes_its_final_samples_from_the_weights_it_saved(stopping, press, monkeypatch):
    """Its last window goes back into the frozen (maybe quantized) model before the save: not the weights the round
    of that step was rendered with."""
    from test_adafactor_backward import _finetune

    cfg, scorer, rendered = stopping
    run = _finetune(cfg, None, "tune", max_grad_norm=0.0, steps=8, sample_every=3)
    _go(run)
    names = ["step000003_0.png", "step000003_1.png"]
    assert _sampled(run) == (names, names) and len(rendered) == 4


# ---------------------------------------------------------------- taking the files


def _taker(tmp_path, prompts=("a cat",), stop=False):
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = SimpleNamespace(sample_prompts=list(prompts))
    tr.job_dir, tr.stop_file = tmp_path, tmp_path / "STOP"
    tr.devices, tr.device = ["cpu"], torch.device("cpu")
    tr.status = SimpleNamespace(data={}, update=lambda **k: tr.status.data.update(k))
    if stop:
        tr.stop_file.touch()
    return tr


def test_a_file_held_open_is_taken_at_the_next_step(tmp_path, monkeypatch):
    """Windows: a virus scanner can hold a new file for a moment. Doing the work and trying to remove the file later
    would do it again at every step."""
    tr = _taker(tmp_path)
    livereq.ask(tmp_path, "save")
    real, held = Path.unlink, [True]

    def unlink(self, *a, **k):
        if held[0] and self.name == "SAVE_NOW":
            raise PermissionError(13, "in use")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert tr._take_requests(True) == set()
    held[0] = False
    assert tr._take_requests(True) == {"save"} and tr._take_requests(True) == set()


def test_nothing_is_taken_when_a_stop_is_there_or_no_step_is_left(tmp_path):
    livereq.ask(tmp_path, "save")
    assert _taker(tmp_path)._take_requests(False) == set()
    assert _taker(tmp_path, stop=True)._take_requests(True) == set()
    assert (tmp_path / "SAVE_NOW").exists()  # (the end of the run clears it)
    tr = _taker(tmp_path)
    tr._offer_requests(False)
    assert not (tmp_path / "SAVE_NOW").exists() and tr.status.data["requests"] is None


# ---------------------------------------------------------------- a race side by side


def test_every_lane_training_now_is_saved_and_sampled_once(tmp_path):
    done = []
    cfg = SimpleNamespace(save_every=0, sample_every=0, sample_prompts=["a cat"], steps=5)
    lanes = [(SimpleNamespace(name=n, cfg=cfg, alive=True, state={"step": s, "losses": [1.0]}), [i])
             for i, (n, s) in enumerate((("a", 1), ("b", 1), ("c", 4)))]
    tr = _taker(tmp_path)
    import contextlib

    tr._rp_bound = lambda v: contextlib.nullcontext()
    tr._rp_view = lambda v: v.name
    tr._rp_load_render = lambda v: done.append(("load", v.name))
    tr.save = lambda view, step: done.append(("save", view, step))
    tr.sample_images = lambda model, step: done.append(("sample", step))
    tr.replicas = [(None, None, "cpu")]
    tr._rp_place = lambda ls: done.append(("place", len(ls)))
    tr._rp_manual_drops = lambda ls: False

    def step(ls):
        for v, _ in ls:
            v.state["step"] = min(v.state["step"] + 1, 5)
        if ls[0][0].state["step"] == 2:
            livereq.ask(tmp_path, "save")
            livereq.ask(tmp_path, "sample")

    tr._rp_step = step
    assert RaceParallelMixin._rp_train_lanes(tr, lanes, 4) == "done"
    # c is at its last step: its final save comes by itself
    assert done == [("save", "a", 2), ("load", "a"), ("sample", 2), ("save", "b", 2), ("load", "b"), ("sample", 2),
                    ("place", 3)]
    assert not list(tmp_path.glob("*_NOW"))


def test_the_winner_stopped_while_it_samples_is_not_sampled_again(tmp_path):
    import contextlib

    tr = _taker(tmp_path)
    cfg = SimpleNamespace(save_every=0, sample_every=0, sample_prompts=["a cat"], steps=9, probe_every=5)
    win = SimpleNamespace(name="a", cfg=cfg, alive=True, state={"step": 0, "losses": [1.0]})
    tr.race = SimpleNamespace(active=None, running=False, schedule=SimpleNamespace(keeps_all=False))
    tr.status.data["samples"], tr.replicas = [], [(None, None, "cpu")]
    tr.face_scorer = tr.body_scorer = None
    for name in ("_race_finish", "_rp_place", "_rp_load_render", "_race_decide", "_race_report", "_free_for_rendering"):
        setattr(tr, name, lambda *a: None)
    tr._rp_plan, tr._rp_view, tr._rp_manual_drops = lambda w: [(w[0], [0])], lambda v: v.name, lambda ls: False
    tr._rp_bound = lambda v: contextlib.nullcontext()
    tr._averaged = lambda replicas=False: contextlib.nullcontext()
    tr._sampling_slots = lambda model, step: contextlib.nullcontext([])
    tr.save = lambda view, step, final=False: "lora"
    tr._sample_jobs = lambda step, n=1: [SimpleNamespace(out_path=tmp_path / f"step{step:06d}_0.png")]
    rendered = []

    def sample_with(slots, step):
        rendered.append(step)
        tr.stop_file.touch()
        tr._sample_finish([str(j.out_path) for j in tr._sample_jobs(step)], step)

    def step(lanes):
        win.state["step"] += 1
        if win.state["step"] == 3:
            livereq.ask(tmp_path, "sample")

    tr._sample_with, tr._rp_step = sample_with, step
    tr._rp_winner(win, None)
    assert rendered == [3] and tr.status.data["samples"] == [str(tmp_path / "step000003_0.png")]


# ---------------------------------------------------------------- what the pages and the instance's agent read


def test_why_a_run_cannot_be_asked_now():
    offered = {"requests": {"save": "", "sample": livereq.NO_PROMPTS}}
    assert livereq.refusal(offered, "save") == ""
    assert livereq.refusal(offered, "sample") == livereq.NO_PROMPTS
    assert livereq.refusal(offered, "save", stopping=True) == livereq.STOPPING
    for status in (None, {}, {"requests": None}, {"requests": "yes"}, {"requests": {}}):  # (loading, done, or older)
        assert livereq.refusal(status, "save") == livereq.NOT_NOW


def test_the_action_bar_wraps_before_stop_and_kill_leave_the_window():
    """Measured in a browser: with a job running the row of buttons needs about 700 px, about 815 px with a queue's
    note in it. Narrower than that Kill, then Stop, were outside the window unless the row may wrap."""
    import re

    css = Path(livereq.__file__).parents[1].joinpath("webui.py").read_text(encoding="utf-8")
    blocks = re.findall(r"@media \(max-width: (\d+)px\) \{(.*?)\n\}", css, re.S)
    rule = ".rz-footer-btns:has(> .rz-now:not(.hidden)) { flex-wrap: wrap !important; }"
    assert [int(width) >= 860 for width, body in blocks if rule in body] == [True]


def test_the_scripts_that_stand_alone_know_the_same_files():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts" / "vast"))
    import rulz_agent

    assert rulz_agent.ASK_FILES == livereq.FILES
    assert (rulz_agent.ASKED, rulz_agent.ASKED_FINETUNE) == (livereq.ASKED, livereq.ASKED_FINETUNE)
    import rulz_remote

    assert rulz_remote.NO_ANSWER == livereq.NO_ANSWER
    for script in ("webui.py", "rulztrainer/jobs_train.py", "scripts/colab/rulz_colab.py"):
        text = (root / script).read_text(encoding="utf-8")
        assert '"STOP", "RACE_DROP", "RACE_PICK", "SAVE_NOW", "SAMPLE_NOW")' in text  # removed as a run starts
    assert json.loads(json.dumps(livereq.FILES)) == {"save": "SAVE_NOW", "sample": "SAMPLE_NOW"}
