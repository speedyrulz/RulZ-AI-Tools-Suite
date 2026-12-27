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


# ---------------------------------------------------------------- what the pages and the instance's agent read


def test_why_a_run_cannot_be_asked_now():
    offered = {"requests": {"save": "", "sample": livereq.NO_PROMPTS}}
    assert livereq.refusal(offered, "save") == ""
    assert livereq.refusal(offered, "sample") == livereq.NO_PROMPTS
    assert livereq.refusal(offered, "save", stopping=True) == livereq.STOPPING
    for status in (None, {}, {"requests": None}, {"requests": "yes"}, {"requests": {}}):  # (loading, done, or older)
        assert livereq.refusal(status, "save") == livereq.NOT_NOW


def test_the_scripts_that_stand_alone_know_the_same_files():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts" / "vast"))
    import rulz_agent

    assert rulz_agent.ASK_FILES == livereq.FILES
    for script in ("webui.py", "rulztrainer/jobs_train.py", "scripts/colab/rulz_colab.py"):
        text = (root / script).read_text(encoding="utf-8")
        assert '"STOP", "RACE_DROP", "RACE_PICK", "SAVE_NOW", "SAMPLE_NOW")' in text  # removed as a run starts
    assert json.loads(json.dumps(livereq.FILES)) == {"save": "SAVE_NOW", "sample": "SAMPLE_NOW"}
