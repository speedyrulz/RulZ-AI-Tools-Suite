"""A training step that is trained again (out of GPU memory, a cuDNN attention failure): the failed attempt's tensors are
let go before the memory is cleaned, its pictures count once for the loss watch and the region watch, the LoRA is the one
of a run without the failure, and an error that is not retried keeps its own text. The real loop (Trainer.run) on
test_run_safety's tiny model, and a parallel race's lockstep step on test_race_parallel's stand-ins, both on the CPU."""
import dataclasses
import gc
import json
import logging
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from rulztrainer import attention
from rulztrainer import dataset as D
from rulztrainer import race_parallel as RP
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.losswatch import LossWatch
from rulztrainer.oom_recovery import classify
from rulztrainer.regions import RegionMap
from rulztrainer.regionwatch import RegionWatch
from rulztrainer.steptry import StepTry
from test_race_parallel import _lane_setup, stubbed  # noqa: F401  (stubbed: the fixed batches)
from test_run_safety import _job, _prepare, _status, rig  # noqa: F401  (rig: the tiny training run)

OOM_TEXT = "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 23.99 GiB"
CUDNN_TEXT = "Expected mha_graph.execute(handle).is_good() to be true, but got false"


class Failure:
    """Wraps a function so that its call number `at` fails with `error()`, holding a tensor in its frame as a real
    forward holds its activations."""

    def __init__(self, fn, at, error):
        self.fn, self.at, self.error, self.calls, self.held = fn, at, error, 0, None

    def __call__(self, *a, **k):
        self.calls += 1
        out = self.fn(*a, **k)
        if self.calls == self.at:
            activations = torch.zeros(64)
            self.held = weakref.ref(activations)
            raise self.error()
        return out

    @property
    def alive(self) -> bool:
        return self.held is not None and self.held() is not None


FAILURES = {"oom": lambda: torch.OutOfMemoryError(OOM_TEXT), "cudnn": lambda: RuntimeError(CUDNN_TEXT)}


def _run(cfg, monkeypatch, name, at=None, kind="oom", retry=True):
    """One run (its batches and caches those of every other run here); returns (trainer, the failure, what was alive
    after each clean-up, the batches the loop drew)."""
    cfg = dataclasses.replace(cfg, job_name=name)
    fail = Failure(T.elementwise_loss, at, FAILURES[kind])
    cleaned, drawn = [], []
    real_free, real_load = T.free_cuda, T.load_batch

    def free():
        real_free()
        cleaned.append(fail.alive)

    def load(batch, c, rng, **k):  # every picture with a parts map: half of it the subject's face, half background
        drawn.append([it.image.name for it in batch])
        got = real_load(batch, c, rng, **k)
        h, w = got[0].shape[-2:]
        parts = torch.zeros(6, h, w, dtype=torch.uint8)
        parts[0, :, : w // 2], parts[3, :, w // 2:] = 255, 255
        meta = [RegionMap(torch.ones(1, h, w), torch.zeros(1, h, w, dtype=torch.bool), None, None, True, parts, "p")
                for _ in batch]
        regions = D.RegionBatch(torch.ones(len(batch), 1, h, w), torch.zeros(len(batch), 1, h, w, dtype=torch.bool),
                                meta, [str(it.text_path) for it in batch])
        return D.LoadedBatch((*got[:3], regions))

    with monkeypatch.context() as m:
        m.setattr(T, "elementwise_loss", fail)
        m.setattr(T, "free_cuda", free)
        m.setattr(T, "load_batch", load)
        m.setattr(T.Trainer, "_shrink_kept_blocks", lambda self: retry)
        m.setattr(attention, "fall_back", lambda compiled=False: retry)
        m.setattr(T.Trainer, "_make_region_watch", lambda self, items, step: RegionWatch(items, self.job_dir))
        tr = T.Trainer(cfg)
        try:
            tr.run()
        finally:
            tr.fail, tr.cleaned = fail, cleaned
    return tr, fail, cleaned, drawn


def _watched(tr) -> tuple:
    loss, region = tr.loss_watch, tr.region_watch
    lines = [json.loads(x) for x in (tr.job_dir / "per_image_loss.jsonl").read_text(encoding="utf-8").splitlines()]
    return (loss.stats, loss.bucket_sum, loss.bucket_cnt, loss.epoch, loss.epoch_obs, lines, region.epoch,
            region.epoch_obs, region.unread, region.buffer, {k: st.seen for k, st in region.stats.items()})


@pytest.fixture
def cfg(rig):
    """Three pictures, two batches a step, six steps, both watches on."""
    c = dataclasses.replace(rig[0], gradient_accumulation=2, loss_watch=True, per_image_lr=True)
    _prepare(c)
    return c


@pytest.mark.parametrize("kind", ["oom", "cudnn"])
def test_a_retried_step_is_the_step_that_did_not_fail(cfg, monkeypatch, kind):
    clean, _, _, batches = _run(cfg, monkeypatch, "clean")
    tr, fail, cleaned, drawn = _run(cfg, monkeypatch, "again", at=6, kind=kind)  # step 3's second batch
    assert fail.held is not None and fail.calls == 12 + 2  # both of its batches ran again
    assert drawn == batches  # the same pictures: none was drawn for the retry
    assert _status(clean.cfg)["losses"] == _status(tr.cfg)["losses"]
    a, b = load_file(str(_job(clean.cfg) / "clean.safetensors")), load_file(str(_job(tr.cfg) / "again.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("kind", ["oom", "cudnn"])
def test_a_retried_steps_pictures_count_once_for_the_watches(cfg, monkeypatch, kind):
    clean = _run(cfg, monkeypatch, "clean")[0]
    tr = _run(cfg, monkeypatch, "again", at=6, kind=kind)[0]
    assert clean.loss_watch.epoch == clean.region_watch.epoch == 3  # (three pictures: closed after every second step)
    assert _watched(tr) == _watched(clean)


@pytest.mark.parametrize("kind", ["oom", "cudnn"])
def test_the_failed_step_is_gone_when_the_memory_is_cleaned(cfg, monkeypatch, kind):
    """empty_cache() inside the except block gives nothing back: the error's traceback holds the step's frames."""
    _, fail, cleaned, _ = _run(cfg, monkeypatch, "again", at=6, kind=kind)
    assert fail.held is not None and not fail.alive
    assert cleaned and not any(cleaned)


@pytest.mark.parametrize("kind", ["oom", "cudnn"])
def test_a_step_that_is_not_trained_again_ends_the_run_with_its_own_error(cfg, monkeypatch, kind):
    with pytest.raises(RuntimeError) as e:
        _run(cfg, monkeypatch, "ends", at=6, kind=kind, retry=False)
    text = {"oom": OOM_TEXT, "cudnn": CUDNN_TEXT}[kind]
    assert str(e.value) == text and any(f.name == "work_batch" for f in e.traceback)  # where it failed is in the log
    st = _status(dataclasses.replace(cfg, job_name="ends"))
    assert st["stage"] == "error" and st["error"].endswith(text)
    assert classify(st["error"]) == ("gpu" if kind == "oom" else None)  # what the WebUI starts it again by


def test_block_swaps_copies_of_the_failed_step_are_forgotten(cfg, monkeypatch):
    seen = []

    class Swap:
        def reset(self):
            gc.collect()
            seen.append(held[0].alive)

    held = []
    real = T.Trainer._setup_checkpointing

    def setup(self, *a, **k):
        real(self, *a, **k)
        self.block_swap = Swap()
        held.append(T.elementwise_loss)

    monkeypatch.setattr(T.Trainer, "_setup_checkpointing", setup)
    _run(cfg, monkeypatch, "swap", at=6)
    assert seen == [False, False]  # before the step's retry, and at the end of the run


# ---------------------------------------------------------------- what the failed try armed and counted


class Held(torch.autograd.Function):
    """An autograd node of the forward that holds something, as a layer's saved activations: `live` tells which of
    them still exist, and so whether the graph they belong to does."""
    live: list = []

    @staticmethod
    def forward(ctx, x):
        ctx.big = torch.zeros(1)
        Held.live.append(weakref.ref(ctx.big))
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return g


class Offload:
    """The step's view of actoffload.ActivationOffload: bytes counted by every forward until they are taken."""

    def __init__(self):
        self.offloaded = 0

    def take_bytes(self):
        n, self.offloaded = self.offloaded, 0
        return n

    def ram_bytes(self):
        return 0, 0


def _armed_run(cfg, monkeypatch, name, at=None, bare=None):
    """One run whose pictures have a body on the left half and background on the right, the trigger found in every
    caption; the first batch of every step has no parts map (bare "parts") or no region map at all ("regions"). Returns
    (trainer, what each forward started with, the failed try's graph nodes alive after each clean-up)."""
    from rulztrainer import regions as R

    cfg = dataclasses.replace(cfg, job_name=name)
    real_loss, real_free, real_load, real_forward = T.elementwise_loss, T.free_cuda, T.load_batch, T.Trainer._forward
    seen, alive, failed, count = [], [], [], {"loss": 0, "load": 0}
    Held.live = []

    def loss(*a, **k):
        count["loss"] += 1
        out = real_loss(*a, **k)
        if count["loss"] == at:
            failed.extend(Held.live)
            raise torch.OutOfMemoryError(OOM_TEXT)
        return out

    def free():
        real_free()
        if failed:
            alive.append(sum(r() is not None for r in failed))

    def load(batch, c, rng, **k):
        got = real_load(batch, c, rng, **k)
        h, w = got[0].shape[-2:]
        without = bare if count["load"] % 2 == 0 else None
        count["load"] += 1
        if without == "regions":
            return D.LoadedBatch((*got[:3], None))
        parts = torch.zeros(7, h, w, dtype=torch.uint8)
        parts[R.PART_BODY_SKIN, :, : w // 2] = parts[R.PART_BACKGROUND, :, w // 2:] = 255
        prior = torch.zeros(1, h, w, dtype=torch.bool)
        prior[:, :, w // 2:] = True
        meta = [RegionMap(torch.ones(1, h, w), prior, None, None, True, None if without == "parts" else parts, "p")
                for _ in batch]
        return D.LoadedBatch((*got[:3], D.RegionBatch(torch.ones(len(batch), 1, h, w), prior.expand(
            len(batch), 1, h, w), meta, [str(it.text_path) for it in batch])))

    def forward(self, model, noisy, *a, **k):
        taps = getattr(model, "_rz_taps", None)
        if not hasattr(model, "audio_noise_seed"):  # (as MiniMax H3's: one draw of its silent sound per forward)
            model.audio_noise_seed = 0
            model.layers[1].register_forward_pre_hook(lambda m, args: (Held.apply(args[0]), *args[1:])
                                                      if torch.is_grad_enabled() and args[0].requires_grad else None)
        seen.append((any(m.hull_arm is not None for m in self.injected.values()),
                     bool(taps is not None and taps.armed), model.audio_noise_seed))
        model.audio_noise_seed += 1
        for o in self.act_offload:
            o.offloaded += 10 ** 9
        return real_forward(self, model, noisy, *a, **k)

    real_setup = T.Trainer._setup_checkpointing

    def setup(self, *a, **k):
        real_setup(self, *a, **k)
        self.act_offload = [Offload()]

    with monkeypatch.context() as m:
        m.setattr(T, "elementwise_loss", loss)
        m.setattr(T, "free_cuda", free)
        m.setattr(T, "load_batch", load)
        m.setattr(T.Trainer, "_forward", forward)
        m.setattr(T.Trainer, "_setup_checkpointing", setup)
        m.setattr(T.Trainer, "_shrink_kept_blocks", lambda self: True)
        m.setattr(T.Trainer, "analyze_dataset", lambda self, items: items)  # (no parser and no detector to download)
        m.setattr(R, "PartsParser", lambda *a, **k: None)
        m.setattr(T.Trainer, "_trigger_positions", lambda self, items, rows: {str(it.text_path): [0, 1] for it in items})
        tr = T.Trainer(cfg)
        tr.run()
    return tr, seen, alive


def _same_run(a, b) -> bool:
    x, y = (load_file(str(_job(t.cfg) / f"{t.cfg.job_name}.safetensors")) for t in (a, b))
    return (_status(a.cfg)["losses"] == _status(b.cfg)["losses"] and x.keys() == y.keys()
            and all(torch.equal(x[k], y[k]) for k in x))


def test_a_retried_step_does_not_use_the_failed_batchs_region_gains(rig, monkeypatch):
    """Hull's region gains are armed for a batch and disarmed after its backward: the failed batch's (the step's second)
    must not act on the first one, which has none, when the step is trained again."""
    cfg = dataclasses.replace(rig[0], gradient_accumulation=2, optimizer="hull", hull_rho=1e-3, hull_regions="parts")
    _prepare(cfg)
    clean, seen, _ = _armed_run(cfg, monkeypatch, "clean", bare="parts")
    tr, again, _ = _armed_run(cfg, monkeypatch, "again", at=6, bare="parts")
    assert [hull for hull, _, _ in seen] == [False, True] * 6 and again == seen[:6] + seen[4:]
    assert _same_run(clean, tr)


def test_a_retried_step_starts_without_the_failed_batchs_attention_taps(rig, monkeypatch):
    """What the taps recorded holds the failed batch's whole graph, on the GPU while the step is trained again."""
    cfg = dataclasses.replace(rig[0], gradient_accumulation=2, attn_localize=True, trigger_word="ohwx")
    _prepare(cfg)
    clean, seen, _ = _armed_run(cfg, monkeypatch, "clean", bare="regions")
    tr, again, alive = _armed_run(cfg, monkeypatch, "again", at=6, bare="regions")
    assert alive and not any(alive)
    assert [taps for _, taps, _ in seen] == [False, True] * 6 and again == seen[:6] + seen[4:]
    assert _same_run(clean, tr)


def test_a_retried_steps_batches_are_logged_once(rig, monkeypatch, caplog):
    """The averages of the step lines, the bytes activation_offload sent to RAM, and MiniMax H3's noise for the silent
    sound of a still (drawn from a counter on the model)."""
    cfg = dataclasses.replace(rig[0], gradient_accumulation=2, attn_localize=True, trigger_word="ohwx")
    _prepare(cfg)

    def logged(name, at=None):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="rulztrainer"):
            seeds = [seed for _, _, seed in _armed_run(cfg, monkeypatch, name, at)[1]]
        lines = [r.getMessage() for r in caplog.records]
        return seeds, [x.split("trigger attention", 1)[1] for x in lines if "trigger attention off" in x], [
            x for x in lines if x.startswith("Activation offload:")]

    seeds, attention, sent = logged("clean")
    assert seeds == list(range(12)) and len(attention) == 2 and len(sent) == 2  # (steps 1 and 5, steps 1 and 3)
    again = logged("again", at=6)  # step 3's second batch
    assert again[0] == [0, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 10, 11]
    assert again[1] == attention and again[2] == sent


def test_everything_a_try_arms_and_counts_is_put_back():
    from rulztrainer import lora as L
    from rulztrainer.alignment import Taps

    replicas = []
    for _ in range(2):
        model = torch.nn.Module()
        model.lin, model._rz_taps, model.audio_noise_seed = torch.nn.Linear(4, 4), Taps([0], [0]), 7
        replicas.append((model, L.inject_lora(model, 2, 2.0, [], names=["lin"]), "cpu"))
    trainer = SimpleNamespace(replicas=replicas, act_offload=[Offload()], dop_values=[0.5], audio_keep_values=[],
                              align_values={"attn": [0.1], "id": [], "body": [], "pairs": [1]})
    tried = StepTry(trainer)
    for model, inj, _ in replicas:
        model._rz_taps.begin([[0]])
        model._rz_taps.set_layout(0, (0, 4), (4, 1))
        model._rz_taps.hidden[0] = model._rz_taps.attn[0] = {0: torch.ones(1)}
        L.arm_face_tap(inj, [torch.ones(4)], lambda: None, print, body_masks=[None])
        L.arm_hull(inj, L.HullArm([None], [None], lambda: None, print))
        model.audio_noise_seed += 3
    trainer.act_offload[0].offloaded = 5
    for values in (trainer.dop_values, trainer.audio_keep_values, *trainer.align_values.values()):
        values.append(9.0)
    tried.undo()
    for model, inj, _ in replicas:
        taps, m = model._rz_taps, inj["lin"]
        assert not (taps.armed or taps.recording or taps.attn_on or taps.hidden or taps.attn or taps.layout)
        assert all(v is None for v in (m.hull_arm, m.face_masks, m.body_masks, m.face_layout, m.face_sink))
        assert model.audio_noise_seed == 7
    assert trainer.act_offload[0].offloaded == 0 and trainer.dop_values == [0.5] and trainer.audio_keep_values == []
    assert trainer.align_values == {"attn": [0.1], "id": [], "body": [], "pairs": [1]}
    StepTry(SimpleNamespace(replicas=[(torch.nn.Module(), {}, "cpu")])).undo()  # a model without any of it


def test_a_failed_side_job_is_gone_when_the_memory_is_cleaned(monkeypatch):
    fail = Failure(lambda: None, 1, FAILURES["oom"])
    cleaned = []
    monkeypatch.setattr(T, "free_cuda", lambda: (gc.collect(), cleaned.append(fail.alive)))
    monkeypatch.setattr(T.log, "exception", lambda *a: None)  # (pytest keeps every log record, and its traceback)
    tr = T.Trainer.__new__(T.Trainer)
    said = {}
    tr.status = SimpleNamespace(update=said.update)
    assert tr._side_job("The probe at step 3", fail, "nothing") == "nothing"
    assert cleaned == [False] and said == {"stage": "training",
                                           "side_job_error": f"The probe at step 3: OutOfMemoryError: {OOM_TEXT}"}


def test_an_analysis_model_that_did_not_fit_is_gone_when_the_memory_is_cleaned(monkeypatch):
    """The second GPU's process: its probes carry on beside what the failed load leaves."""
    from rulztrainer import archs, attention, int8_attention, lora_merge, multigpu
    from rulztrainer import probeworker as PW
    from test_loratest_companions import Sampled

    arch = SimpleNamespace(label="Tiny", name="tiny", get_vae=lambda cfg, mdir: None,
                           lora_module_names=lambda m, targets, blocks, te: ["layers.0.attn.q"])
    for owner, name, value in ((torch.cuda, "set_device", None), (archs, "detect_arch", arch),
                               (attention, "set_backend", None), (int8_attention, "configure", None),
                               (lora_merge, "load_sample", Sampled()), (lora_merge, "require_merged", None),
                               (multigpu, "gpu_memory_summary", "")):
        monkeypatch.setattr(owner, name, lambda *a, _value=value, **k: _value)
    fail, cleaned = Failure(lambda *a: None, 1, FAILURES["oom"]), []
    monkeypatch.setattr(PW.Renderer, "_load_analysis", lambda self, analysis: fail(analysis))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleaned.append(fail.alive))
    cfg = {"sample_model_path": "other.safetensors", "lora_targets": ["q"], "lora_rank": 4, "lora_alpha": 4.0}
    r = PW.Renderer(cfg, None, "cpu", analysis={})
    assert OOM_TEXT in r.analysis_error and r.model is None and r.slot is not None
    assert cleaned == [False]
    cleaned.clear()
    with pytest.raises(torch.OutOfMemoryError):  # an analysis process alone: nothing left for it to do
        fail.calls = 0
        PW.Renderer(cfg, None, "cpu", probes=False, analysis={})


# ---------------------------------------------------------------- the parallel race


def _race_step(monkeypatch, tmp_path, at, retry=True, name="again"):
    """One lockstep step of two lanes, two batches each, whose loss call number `at` runs out of memory (None: none
    does). Every lane has its own pictures, and the noise of its generator."""
    from rulztrainer import losses

    fake, (a, b, _), _ = _lane_setup(ga=2)
    for v in (a, b):
        (tmp_path / name / v.name).mkdir(parents=True)
        v.cfg = dataclasses.replace(v.cfg, loss_watch=True)
        v.state["loss_watch"] = LossWatch(v.cfg, [], tmp_path / name / v.name)
        names = [f"{v.name}{i}.png" for i in range(99)]
        v.state["batch_iter"] = ([SimpleNamespace(key=n)] for n in names)
    for model, _, _ in fake.replicas:
        model.audio_noise_seed = 5
        model.register_forward_pre_hook(lambda m, args: setattr(m, "audio_noise_seed", m.audio_noise_seed + 1))
    fake._shrink_kept_blocks = (lambda: retry) if isinstance(retry, bool) else retry
    fail = Failure(losses.elementwise_loss, at, FAILURES["oom"])
    cleaned = []
    lanes = fake._rp_plan([a, b])
    fake._rp_place(lanes)
    with monkeypatch.context() as m:
        m.setattr(losses, "elementwise_loss", fail)
        m.setattr(T, "free_cuda", lambda: (gc.collect(), cleaned.append(fail.alive)))
        fake._rp_step(lanes)
    return fake, a, b, fail, cleaned


def test_a_parallel_races_retried_step_counts_once_and_cleans_up_after_the_error(stubbed, monkeypatch, tmp_path):
    fake, a, b, fail, cleaned = _race_step(monkeypatch, tmp_path, at=4)
    assert fail.held is not None and cleaned == [False]
    for v in (a, b):
        watch = v.state["loss_watch"]
        assert v.state["step"] == 1 and watch.epoch_obs == 2  # its two batches, not the failed attempt's as well
        assert sum(st.seen for st in watch.stats.values()) == 2


def test_a_parallel_races_retried_step_is_the_step_that_did_not_fail(stubbed, monkeypatch, tmp_path):
    """The same pictures, noise levels and noise: before, the failed try's pictures were skipped for that pass, and the
    loss watch never heard of them."""
    def after(run):
        fake, a, b, fail, _ = run
        lanes = [(sorted(v.state["loss_watch"].stats), v.state["loss_watch"].stats, v.state["losses"],
                  [p.detach().tolist() for p in v.state["params"]], v.state["gen"].get_state().tolist(),
                  next(v.state["batch_iter"])[0].key) for v in (a, b)]
        return lanes, [model.audio_noise_seed for model, _, _ in fake.replicas], fail.calls

    clean, seeds, calls = after(_race_step(monkeypatch, tmp_path, at=None, name="clean"))
    assert [lane[0] for lane in clean] == [["a0.png", "a1.png"], ["b0.png", "b1.png"]]
    assert [lane[-1] for lane in clean] == ["a2.png", "b2.png"] and seeds == [7, 7] and calls == 4
    stubbed["n"] = 0  # the same tensors again
    lanes, again, tried = after(_race_step(monkeypatch, tmp_path, at=4))
    assert lanes == clean and again == seeds and tried > calls


def test_a_parallel_race_that_never_fits_gives_up_when_nothing_is_left_to_shrink(stubbed, monkeypatch, tmp_path):
    """The retry trains the same pictures, so it can run out again: each time blocks are given back, until none keep
    their activations; then the error ends the run."""
    kept, tries = [4], []

    def shrink():
        tries.append(kept[0])
        kept[0] //= 2
        return tries[-1] > 0

    monkeypatch.setattr(RP, "forward_backward", lambda *a, **k: (_ for _ in ()).throw(FAILURES["oom"]()))
    with pytest.raises(torch.OutOfMemoryError):
        _race_step(monkeypatch, tmp_path, at=None, retry=shrink)
    assert tries == [4, 2, 1, 0] and stubbed["n"] == 4  # (every lane's batches were drawn once)


def test_a_parallel_race_with_nothing_left_to_shrink_ends_with_its_own_error(stubbed, monkeypatch, tmp_path):
    with pytest.raises(torch.OutOfMemoryError) as e:
        _race_step(monkeypatch, tmp_path, at=4, retry=False)
    assert str(e.value) == OOM_TEXT


def test_a_batch_run_on_its_own_still_tells_the_loss_watch(tmp_path):
    """forward_backward for a caller without a step around it (no list to collect into)."""
    fake, (a, _, _), _ = _lane_setup()
    watch = LossWatch(TrainConfig(loss_watch=True), [], tmp_path)
    ctx = SimpleNamespace(cfg=a.cfg, loss_watch=watch, look=None)
    job = (fake.replicas[0], [SimpleNamespace(key="k")], torch.zeros(1, 4, 1, 1), torch.zeros(1, 2, 3),
           torch.ones(1, 2).bool(), torch.full((1,), 0.5), torch.ones(1, 4, 1, 1), None, 1, 1, ctx)
    RP.forward_backward(job)
    assert watch.epoch_obs == 1
