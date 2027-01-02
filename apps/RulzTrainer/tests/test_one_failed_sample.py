"""One picture of a sample round that fails to render does not cost the others: they stay in the run's samples and get
their likeness scores (after OneTrainer's per-item errors, their #1688). A likeness probe round still fails as a whole,
since its score compares fixed sets of pictures, and an out-of-memory error keeps its road."""
import contextlib
import gc
import logging
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import archs
from rulztrainer import trainer as T
from rulztrainer.facesim import FaceScore
from test_run_safety import _go, _job, _status, rig  # noqa: F401  (rig: the fixture)


@pytest.fixture
def quiet(monkeypatch):
    """A log nobody keeps: pytest keeps every record, and with an error's the traceback and all it holds."""
    log = logging.Logger("quiet")
    log.addHandler(logging.NullHandler())
    monkeypatch.setattr(T, "log", log)


PROMPTS = ["a cat", "a dog", "a fox"]


class Scorer:
    """A face scorer that finds the same face in every picture."""

    def __init__(self):
        self.seen = []

    def score(self, path, step=0, index=0, **k):
        self.seen.append((Path(path).name, step, index))
        return FaceScore(step, str(path), index, 1, 0.5, 50.0, "ref")


def _failing(fail: dict, calls: list):
    """arch.sample: raises fail[seed] for that seed, else a latent."""
    def sample(*a, seed=0, **k):
        calls.append(seed)
        if seed in fail:
            raise fail[seed]
        return torch.zeros(1, 128, 4, 4)

    return sample


# ---------------------------------------------------------------- the round in a whole run


def test_the_other_pictures_of_the_round_are_kept_and_scored(rig, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_every, cfg.sample_before_training = list(PROMPTS), 4, False
    cfg.sample_seed, cfg.sample_walk_seed = 1, True  # (seeds 1, 2, 3: how the stubbed render tells them apart)
    calls, scorer = [], Scorer()
    monkeypatch.setattr(archs.arch_by_name("moss_image"), "sample",
                        _failing({2: ValueError("the start picture cannot be read")}, calls))
    monkeypatch.setattr(T.Trainer, "_make_face_scorer", lambda self: scorer)
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["step"] == 6
    kept = [f"step{s:06d}_{i}.png" for s in (6, 4) for i in (0, 2)]  # (the in-loop round and the final one)
    assert [Path(p).name for p in st["samples"]] == kept and calls == [1, 2, 3] * 2
    # each score under its own prompt's number: the third picture is not taken for the second prompt's
    assert scorer.seen == [("step000004_0.png", 4, 0), ("step000004_2.png", 4, 2),
                           ("step000006_0.png", 6, 0), ("step000006_2.png", 6, 2)]
    assert [(s["step"], s["prompt_index"]) for s in st["face_scores"]] == [(4, 0), (4, 2), (6, 0), (6, 2)]
    log = (_job(cfg) / "train.log").read_text(encoding="utf-8")
    assert "a dog" in log and "the start picture cannot be read" in log
    assert "the start picture cannot be read" in st["side_job_error"]


def test_a_round_whose_every_picture_failed_fails_as_before(rig, monkeypatch):
    cfg, _, _ = rig
    cfg.sample_prompts, cfg.sample_every, cfg.sample_before_training = list(PROMPTS), 4, False
    cfg.sample_seed, cfg.sample_walk_seed = 1, True  # (seeds 1, 2, 3: how the stubbed render tells them apart)
    calls = []
    monkeypatch.setattr(archs.arch_by_name("moss_image"), "sample",
                        _failing({n: ValueError(f"picture {n}") for n in (1, 2, 3)}, calls))
    _go(cfg)
    st = _status(cfg)
    assert st["stage"] == "finished" and st["samples"] == [] and calls == [1, 2, 3] * 2
    assert st["side_job_error"] == "The final samples: ValueError: picture 1"  # the first one's error


# ---------------------------------------------------------------- the round by itself


def _trainer(tmp_path, sizes, monkeypatch, sample):
    """A trainer that renders jobs of these sizes through the real _render_round."""
    tr = object.__new__(T.Trainer)
    tr.cfg = SimpleNamespace(sample_shift=0.0, sample_skip_layer=-1, sample_downscale=1, sample_sampler="euler")
    tr.arch = SimpleNamespace(name="fake", pad_embeds=lambda es: (torch.stack(es), None), sample=sample,
                              decode_latents=lambda vae, lat: torch.zeros(1, 3, 8, 8))
    tr.status = SimpleNamespace(data={}, update=lambda **k: tr.status.data.update(k))
    tr.sample_graphs = set()
    text = tmp_path / "text.safetensors"
    save_file({"embeds": torch.zeros(3, 4)}, str(text))
    jobs = [T.RenderJob(f"prompt {i}", w, h, 2, 1.0, i, tmp_path / f"step000010_{i}.png", f"sample {i + 1}",
                        text_path=text) for i, (w, h) in enumerate(sizes)]
    return tr, jobs


def _slot(device):
    return T.SampleSlot(object(), device, None)


def _names(paths):
    return [Path(p).name for p in paths]


def test_out_of_memory_leaves_out_the_pictures_of_that_size_and_larger_only(tmp_path, monkeypatch):
    """The same GPU is not asked for another picture of the size that did not fit (today's cost of such a round: one
    failed render, not one per prompt); smaller ones (an edit run's pairs have their own sizes) still render."""
    calls = []

    def sample(*a, width, height, seed, **k):
        calls.append(seed)
        if width * height >= 64 * 64 and seed != 0:
            raise torch.OutOfMemoryError("sampling ran out")
        return torch.zeros(1, 128, 4, 4)

    tr, jobs = _trainer(tmp_path, [(64, 64), (64, 64), (64, 64), (96, 64), (32, 64)], monkeypatch, sample)
    paths = tr._render_samples([_slot("cpu")], jobs, None, None, T._Board(tr.status, ""))
    assert calls == [0, 1, 4] and _names(paths) == ["step000010_0.png", "step000010_4.png"]
    assert "sampling ran out" in tr.status.data["side_job_error"] and "3 of 5" in tr.status.data["side_job_error"]


def test_a_gpu_without_the_memory_leaves_its_pictures_to_the_other(tmp_path, monkeypatch):
    def sample(model, *a, device, seed, **k):
        if device == "gpu0":
            raise torch.OutOfMemoryError("gpu0 is full")
        return torch.zeros(1, 128, 4, 4)

    tr, jobs = _trainer(tmp_path, [(64, 64)] * 4, monkeypatch, sample)
    monkeypatch.setattr("rulztrainer.multigpu._device_ctx", lambda d: contextlib.nullcontext())
    paths = tr._render_samples([_slot("gpu0"), _slot("gpu1")], jobs, None, None, T._Board(tr.status, ""))
    assert _names(paths) == [f"step000010_{i}.png" for i in range(4)]
    assert "side_job_error" not in tr.status.data  # nothing is missing


def test_out_of_memory_everywhere_is_raised_as_out_of_memory(tmp_path, monkeypatch):
    calls = []

    def sample(*a, seed, **k):
        calls.append(seed)
        raise torch.OutOfMemoryError("no room")

    tr, jobs = _trainer(tmp_path, [(64, 64)] * 3, monkeypatch, sample)
    with pytest.raises(torch.OutOfMemoryError, match="no room"):
        tr._render_samples([_slot("cpu")], jobs, None, None, T._Board(tr.status, ""))
    assert calls == [0]


def test_a_failed_render_is_gone_before_the_next_one_starts(tmp_path, monkeypatch, quiet):
    held, alive = [], []

    def sample(*a, seed, **k):
        alive.append([r() is not None for r in held])
        activations = torch.zeros(1, 128, 4, 4)
        held.append(weakref.ref(activations))
        if seed == 0:
            raise RuntimeError("failed half way")
        return activations

    tr, jobs = _trainer(tmp_path, [(64, 64)] * 2, monkeypatch, sample)
    gc.disable()
    try:
        assert len(tr._render_samples([_slot("cpu")], jobs, None, None, T._Board(tr.status, ""))) == 1
    finally:
        gc.enable()
    assert alive == [[], [False]]


def test_probes_and_other_rounds_still_stop_at_the_first_failure(tmp_path, monkeypatch):
    calls = []
    tr, jobs = _trainer(tmp_path, [(64, 64)] * 3, monkeypatch, _failing({1: ValueError("a probe picture")}, calls))
    with pytest.raises(ValueError, match="a probe picture"):
        tr._render_round([_slot("cpu")], jobs, None, None, T._Board(tr.status, ""))
    assert calls == [0, 1]


def test_a_round_rendered_here_from_its_own_weights_keeps_the_rest_for_samples_only(tmp_path, monkeypatch):
    """A round that a helper or the second GPU did not finish renders here: the same rule, by the kind of round."""
    calls = []
    tr, jobs = _trainer(tmp_path, [(64, 64)] * 3, monkeypatch, _failing({1: ValueError("unreadable")}, calls))
    tr.injected = {}
    tr._free_for_rendering = lambda: None
    model = torch.nn.Module()
    tr._sampling_slots = lambda m, s: contextlib.nullcontext([T.SampleSlot(model, "cpu", None)])
    monkeypatch.setattr(T, "load_text_embeds", lambda cfg, text: torch.zeros(3, 4))
    monkeypatch.setattr(T, "render_negative", lambda t, kind: "")
    assert _names(tr._render_from_state(model, 10, {}, jobs, "sample")) == ["step000010_0.png", "step000010_2.png"]
    with pytest.raises(ValueError, match="unreadable"):
        tr._render_from_state(model, 10, {}, jobs, "probe")


# ---------------------------------------------------------------- a failed side job's memory


def test_a_failed_side_job_is_gone_before_the_memory_is_given_back(monkeypatch, quiet):
    """The error's traceback holds the failed render's tensors for as long as its except block runs: a clean-up in
    there hands nothing back."""
    held, at_clean_up = [], []

    def job():
        activations = torch.zeros(8)
        held.append(weakref.ref(activations))
        raise torch.OutOfMemoryError("no room")

    monkeypatch.setattr(T, "free_cuda", lambda: at_clean_up.append(held[0]() is not None))
    tr = object.__new__(T.Trainer)
    tr.status = SimpleNamespace(update=lambda **k: None)
    gc.disable()
    try:
        assert tr._side_job("Sampling at step 4", job, "fallback") == "fallback"
    finally:
        gc.enable()
    assert at_clean_up == [False]


# ---------------------------------------------------------------- the second GPU's process (sample_async)


def _process_round(monkeypatch, fail, kind="sample"):
    """One round through the trainer's side (ProbeProcess.submit) and the process's (_serve, Renderer.render)."""
    import queue

    from rulztrainer import lora as L
    from rulztrainer import probeworker as PW

    sent, incoming = [], queue.Queue()
    w = object.__new__(PW.ProbeProcess)
    w.queue, w._next_id, w.conn = [], 1, SimpleNamespace(send=incoming.put)
    w.error, w.log_path = None, "probe.log"
    jobs = [SimpleNamespace(seed=i, prompt="p", shown="", out_path=f"{i}.png", width=64, height=64, frames=1,
                            label=f"sample {i}") for i in range(3)]

    def render_round(self, slots, js, neg_e, neg_m, board, on_done=None, guard=None):
        def one(slot, job):
            if job.seed in fail:
                raise fail[job.seed]
            return job.out_path

        one = guard(one) if guard is not None else one
        return [one(slots[0], j) for j in js]

    monkeypatch.setattr(T.Trainer, "_render_round", render_round)
    monkeypatch.setattr(T, "load_text_embeds", lambda cfg, text: torch.zeros(3, 4))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    r = object.__new__(PW.Renderer)
    tr = object.__new__(T.Trainer)
    tr.cfg, tr.status = SimpleNamespace(), PW._Quiet()
    tr.arch = SimpleNamespace(pad_embeds=lambda es: (torch.stack(es), None))
    tr.negative_prompt = lambda kind="probe": ""
    r.tr, r.slot, r.injected, r.shared = tr, T.SampleSlot(torch.nn.Module(), "cpu", None), {}, False
    monkeypatch.setattr(L, "mirror_lora", lambda *a, **k: None)
    w.submit(10, jobs, {}, kind=kind)
    incoming.put(("stop",))
    # (the sent job is read before the stop: _serve drains its queue first, so hand the stop over once it answered)
    messages = [incoming.get(), incoming.get()]
    asked = threading_queue(messages, sent)
    PW._serve(asked, r)
    return sent


def threading_queue(messages, sent):
    """A connection that gives the job, then the stop once the job's answer (or error) was sent."""
    import threading

    answered = threading.Event()

    def recv():
        if len(messages) == 1:
            answered.wait(10)
        return messages.pop(0)

    def send(msg):
        sent.append(msg)
        answered.set()

    return SimpleNamespace(recv=recv, send=send)


def test_the_second_gpus_process_keeps_the_rest_of_a_sample_round(monkeypatch):
    sent = _process_round(monkeypatch, {1: ValueError("unreadable")})
    assert sent[0][0] == "reply" and sent[0][2][:2] == ("done", ["0.png", "2.png"])


def test_out_of_memory_in_the_process_still_moves_the_work_to_the_training_gpu(monkeypatch):
    """The trainer answers a failed process by rendering everything on the training GPU from there on: that is what an
    out-of-memory error on the second GPU leads to, so the process must not swallow it."""
    sent = _process_round(monkeypatch, {1: torch.OutOfMemoryError("the second GPU is full")})
    assert sent[0][0] == "error" and "the second GPU is full" in sent[0][1]


def test_a_probe_round_in_the_process_still_fails_whole(monkeypatch):
    sent = _process_round(monkeypatch, {1: ValueError("unreadable")}, kind="probe")
    assert sent[0][0] == "error" and "unreadable" in sent[0][1]


def test_the_trainer_says_which_pictures_the_second_gpu_did_not_render(tmp_path, caplog):
    tr = object.__new__(T.Trainer)
    data = {}
    tr.status = SimpleNamespace(data=data, update=lambda **k: data.update(k))
    finished = []
    tr._sample_finish = lambda paths, step: finished.append((paths, step))
    jobs = [SimpleNamespace(out_path=tmp_path / f"step000010_{i}.png", prompt=f"prompt {i}", shown="") for i in range(3)]
    paths = [str(jobs[0].out_path), str(jobs[2].out_path)]
    p = SimpleNamespace(step=10, jobs=jobs)
    tr.sample_worker = SimpleNamespace(pending_of=lambda kind: p, ready_analysis=lambda kind: True, device="cuda:1",
                                       take_sample=lambda wait: (p, paths), log_path=tmp_path / "probe_worker.log")
    with caplog.at_level("WARNING", logger=T.log.name):
        tr._sample_take(12)
    assert finished == [(paths, 10)]
    assert "1 of 3" in data["side_job_error"] and "prompt 1" in caplog.text and "probe_worker.log" in caplog.text
