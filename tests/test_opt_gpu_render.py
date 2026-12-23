"""GPU and host memory the scorers and the render helper must give back: a parked Whisper keeps its half precision, and
a failed load, self-check or round is freed once its traceback no longer holds the model."""
import gc
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_render_helper import drive, lora_bytes, read_json, ready_state, world  # noqa: F401 - world is a fixture

from rulzmusic import renderhelper as rh
from rulzmusic.scores import lyrics

REAL_LOAD = rh.load_renderer


# ---------------------------------------------------------------- lyrics.py: a parked Whisper


class Transcriber:
    """What LyricScorer uses of WhisperTranscriber, computing for real with the features in `self.dtype`."""

    def __init__(self):
        self.device, self.dtype = torch.device("cuda"), torch.float16
        self.model = torch.nn.Linear(64, 64).half()
        self.ran = []

    def transcribe(self, wave16k):
        out = self.model(torch.ones(1, 64).to(self.device, self.dtype))  # raises when the dtypes differ
        self.ran.append(out.dtype)
        return {"text": "hello world"}


@pytest.fixture
def cuda_scorer():
    """A LyricScorer as built for CUDA (its weights are in half precision)."""
    scorer = lyrics.LyricScorer.__new__(lyrics.LyricScorer)
    scorer.device, scorer.transcriber = "cuda", Transcriber()
    return scorer


def size(model):
    return sum(p.nbytes for p in model.parameters())


def test_parking_whisper_keeps_half_precision_and_its_size(cuda_scorer):
    transcriber = cuda_scorer.transcriber
    before, weights = size(transcriber.model), transcriber.model.weight.detach().clone()
    cuda_scorer.to("cpu")
    assert size(transcriber.model) == before
    assert transcriber.model.weight.dtype == transcriber.dtype == torch.float16
    assert transcriber.device == torch.device("cpu") and cuda_scorer.device == "cpu"
    assert torch.equal(transcriber.model.weight, weights)


def test_a_parked_whisper_that_must_score_on_the_cpu_runs_in_float32(cuda_scorer):
    transcriber = cuda_scorer.transcriber
    before = size(transcriber.model)
    cuda_scorer.to("cpu")
    assert size(transcriber.model) == before  # (parked, not converted ahead of time)
    out = cuda_scorer.score(np.zeros(16000, dtype=np.float32), 16000, "hello world")
    assert out == {"wer": 0.0, "transcript": "hello world"}
    assert transcriber.ran == [torch.float32]
    assert transcriber.model.weight.dtype == transcriber.dtype == torch.float32


def test_a_second_move_back_that_fails_half_way_is_repaired_too(cuda_scorer):
    transcriber = cuda_scorer.transcriber
    cuda_scorer.to("cpu")
    cuda_scorer.score(np.zeros(16000, dtype=np.float32), 16000, "hello world")  # the first repair
    cuda_scorer.to("cpu")
    transcriber.model.half()  # what a move that broke off leaves: other weights than transcriber.dtype says
    assert transcriber.dtype == torch.float32
    cuda_scorer.score(np.zeros(16000, dtype=np.float32), 16000, "hello world")
    assert transcriber.model.weight.dtype == torch.float32


def test_going_back_to_cuda_still_asks_for_half_precision(cuda_scorer):
    transcriber = cuda_scorer.transcriber
    cuda_scorer.to("cpu")
    asked = []
    transcriber.model.to = lambda *a: asked.append(a)  # no CUDA here
    cuda_scorer.to("cuda")
    assert asked == [(torch.device("cuda"), torch.float16)] and transcriber.dtype == torch.float16


# ---------------------------------------------------------------- renderhelper.py: what a failure leaves on the GPU


class Stage:
    """A stage whose render runs out of memory."""

    def __init__(self):
        self.weights = torch.zeros(100, 100)

    def render(self, *a, **k):
        big = self.weights + 1  # noqa: F841 - a tensor in flight, held by the traceback
        raise RuntimeError("CUDA out of memory")


@pytest.fixture
def real(world, monkeypatch):  # noqa: F811
    """The real load_renderer on a Stage; `seen` has, per release_gpu call, whether the stage was still alive."""
    r = SimpleNamespace(stage=None, seen=[], scorer_error=None)

    def stage_factory(prepare, device):
        stage = Stage()
        r.stage = weakref.ref(stage)
        return stage, {"dit": torch.nn.Linear(2, 2)}

    def scorer_factory(prepare, device):
        if r.scorer_error:
            raise RuntimeError(r.scorer_error)

    def release():
        gc.collect()
        r.seen.append("alive" if r.stage is not None and r.stage() is not None else "gone")

    monkeypatch.setattr(rh, "load_renderer", REAL_LOAD)
    monkeypatch.setattr(rh, "default_stage_factory", stage_factory)
    monkeypatch.setattr(rh, "default_scorer_factory", scorer_factory)
    monkeypatch.setattr(rh, "device_info", lambda device: dict(world.info))
    monkeypatch.setattr(rh, "release_gpu", release)
    return r


def not_ready(w, h):
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    return read_json(w.base / "prepare/not_ready.json")["reason"]


def test_a_failed_load_gives_the_gpu_back(world, real):  # noqa: F811
    real.scorer_error = "CUDA out of memory (scorer)"
    world.write_prepare()
    h = world.make()
    assert "Out of GPU memory loading the model on cuda:1" in not_ready(world, h)
    assert real.seen == ["gone"]
    assert h.next_prepare - time.time() > rh.RETRY_PREPARE - 60
    h.next_prepare = 0.0  # and after every further try
    drive(h, lambda: len(real.seen) >= 2, timeout=5.0)
    assert real.seen == ["gone", "gone"]


def test_a_failed_pool_load_leaves_the_parent_process_alone(world, real, monkeypatch):  # noqa: F811
    """The pool's parent holds no CUDA memory (and must not import torch for this)."""
    def load(self, local):
        raise RuntimeError("no GPU loaded")

    monkeypatch.setattr(rh.Helper, "_load_engine", load)
    world.write_prepare()
    h = world.make(device="cuda:0,cuda:1")
    assert h.use_pool
    assert "no GPU loaded" in not_ready(world, h)
    assert real.seen == []


def test_a_failed_self_check_render_frees_the_model_before_the_wait(world, real):  # noqa: F811
    world.write_prepare()
    h = world.make()
    assert not_ready(world, h) == "Could not prepare: RuntimeError: CUDA out of memory" == h.not_ready_reason
    assert real.seen and set(real.seen) == {"gone"}
    assert h.renderer is None and 0 < h.next_prepare - time.time() <= 60.0


def test_a_failed_round_is_released_after_its_tensors_are_gone(world, monkeypatch):  # noqa: F811
    h = ready_state(world)
    tensor, seen = [], []

    def render(rnd, prompts, state=None):
        big = torch.zeros(1000)
        tensor.append(weakref.ref(big))
        raise RuntimeError("CUDA out of memory")

    def release():
        gc.collect()
        seen.append(("alive" if tensor[0]() is not None else "gone",
                     (world.base / "failed/000001_probe_100/error.json").exists()))

    monkeypatch.setattr(world.renderer, "render", render)
    monkeypatch.setattr(rh, "release_gpu", release)
    world.add_round("000001_probe_100", "probe", 100, lora=lora_bytes({"x": torch.zeros(1)}))
    drive(h, lambda: bool(seen))
    assert seen == [("gone", True)]  # the instance was told first
    assert "out of memory" in read_json(world.base / "failed/000001_probe_100/error.json")["error"]
    assert h.renderer is world.renderer and h.status.data["state"] == "ready"
