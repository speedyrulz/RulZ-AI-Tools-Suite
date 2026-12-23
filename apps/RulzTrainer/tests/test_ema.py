"""Weight average (rulztrainer.ema): per-image decay, swapping the average in and out, state, and the trainer's use of
it (saves and probes get the average, training states keep the raw weights and the average next to them)."""
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer.ema import LoraEMA  # noqa: E402
from rulztrainer.moss.model import MOSSImageTransformer  # noqa: E402

TINY = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=3, text_dim=32, freq_dim=16, latent_channels=128)
TARGETS = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]


def lora(seed=0):
    torch.manual_seed(seed)
    model = MOSSImageTransformer(**TINY)
    return model, L.inject_lora(model, 4, 4.0, TARGETS)


def params(inj):
    return [p for m in inj.values() for p in (m.lora_down.weight, m.lora_up.weight)]


def test_decay_warm_up_cap_and_per_image():
    _, inj = lora()
    ema = LoraEMA(inj, 0.98)
    assert ema.image_decay(0) == pytest.approx(0.1) and ema.image_decay(8) == pytest.approx(0.5)
    assert ema.image_decay(1000) == 0.98  # the warm-up (1 + n) / (10 + n) reaches 0.98 at n = 440
    assert ema.image_decay(439) < 0.98
    short = LoraEMA(inj, 0.98, total_images=100)
    assert short.image_decay(10_000) == pytest.approx(0.96)  # capped at 1 - 4 / total images
    ema.images = 500
    assert ema.step_decay(2) == pytest.approx(0.98 ** 2)
    with pytest.raises(ValueError):
        LoraEMA(inj, 1.0)


def test_one_step_of_two_images_equals_two_steps_of_one():
    _, inj = lora()
    a, b = LoraEMA(inj, 0.98), LoraEMA(inj, 0.98)
    with torch.no_grad():
        for p in params(inj):
            p.add_(1.0)  # constant weights after the shadows were taken
    a.update(images=2)
    b.update(images=1)
    b.update(images=1)
    assert a.images == b.images == 2
    for x, y in zip(a.shadow, b.shadow):
        assert torch.allclose(x, y, atol=1e-6)


def test_shadow_follows_the_closed_form():
    _, inj = lora()
    ema = LoraEMA(inj, 0.9)
    p0 = [p.detach().clone() for p in params(inj)]
    weights = []
    for k in range(5):
        with torch.no_grad():
            for p in params(inj):
                p.add_(0.1)
        weights.append([p.detach().clone() for p in params(inj)])
        ema.update()
    want = [w.clone() for w in p0]  # shadow_k = d_k * shadow_(k-1) + (1 - d_k) * w_k
    for k in range(5):
        d = min(0.9, (1 + k) / (10 + k))
        want = [d * s + (1 - d) * w for s, w in zip(want, weights[k])]
    for s, w in zip(ema.shadow, want):
        assert torch.allclose(s, w, atol=1e-6)


def test_applied_swaps_in_and_restores_bitwise():
    _, inj = lora()
    ema = LoraEMA(inj, 0.98)
    with torch.no_grad():
        for p in params(inj):
            p.normal_()
    raw = [p.detach().clone() for p in params(inj)]
    ema.update()
    with ema.applied():
        assert all(torch.equal(p, s) for p, s in zip(params(inj), ema.shadow))
        with ema.applied():  # nested: still the average, and the inner exit restores nothing yet
            pass
        assert all(torch.equal(p, s) for p, s in zip(params(inj), ema.shadow))
        with pytest.raises(RuntimeError):
            ema.update()
    assert all(torch.equal(p, r) for p, r in zip(params(inj), raw))
    with pytest.raises(KeyError):
        with ema.applied():
            raise KeyError("render failed")
    assert all(torch.equal(p, r) for p, r in zip(params(inj), raw)) and not ema.applied_now


def test_state_round_trip_mismatch_and_reset():
    _, inj = lora()
    ema = LoraEMA(inj, 0.98)
    with torch.no_grad():
        for p in params(inj):
            p.add_(1.0)
    ema.update(images=3)
    sd = ema.state_dict()
    other = LoraEMA(inj, 0.98)
    other.load_state_dict(sd)
    assert other.images == 3 and other.updates == 1
    assert all(torch.equal(x, y) for x, y in zip(other.shadow, ema.shadow))
    _, inj2 = lora()
    with pytest.raises(ValueError):
        LoraEMA({k: v for k, v in list(inj2.items())[:-1]}, 0.98).load_state_dict(sd)
    other.reset()
    assert other.images == 0 and all(torch.equal(s, p) for s, p in zip(other.shadow, params(inj)))


def _trainer(tmp_path, inj, model, decay=0.98):
    from rulztrainer import archs
    from rulztrainer.config import TrainConfig
    from rulztrainer.trainer import Status, Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.cfg = TrainConfig(job_name="t", output_dir=str(tmp_path), lora_ema=decay, lora_save_dtype="fp32")
    trainer.job_dir = tmp_path
    trainer.arch = archs.arch_by_name("moss_image")
    trainer.status = Status(tmp_path / "status.json")
    trainer.dp = trainer.balancer = trainer.race = None
    trainer.res_stage = 0
    trainer.replicas = [(model, inj, "cpu")]
    trainer.ema = LoraEMA(inj, decay) if decay else None
    trainer.resumed_ema = None
    return trainer


def test_trainer_saves_the_average_and_states_keep_raw_weights(tmp_path):
    from safetensors.torch import load_file

    from rulztrainer.trainer import build_optimizer, build_scheduler

    model, inj = lora()
    trainer = _trainer(tmp_path, inj, model)
    with torch.no_grad():
        for p in params(inj):
            p.normal_()
    trainer.ema.update(images=20)
    raw = [p.detach().clone() for p in params(inj)]
    path = trainer.save(inj, 10)
    saved = load_file(str(path))
    name = next(iter(inj))
    k = trainer.ema.keys.index(f"{name}.lora_down")
    assert torch.equal(saved[f"diffusion_model.{name}.lora_down.weight"], trainer.ema.shadow[k])
    assert all(torch.equal(p, r) for p, r in zip(params(inj), raw))  # training goes on with the raw weights
    # a training state keeps the raw weights and the average beside them; loading restores both
    opt = build_optimizer(trainer.cfg.__class__(optimizer="adamw"), list(L.lora_parameters(inj)))
    sched = build_scheduler(trainer.cfg, opt)
    gen, rng = torch.Generator().manual_seed(0), random.Random(0)
    state = trainer.save_state(10, inj, opt, sched, gen, rng)
    assert torch.equal(load_file(str(state / "lora.safetensors"))[f"diffusion_model.{name}.lora_down.weight"], raw[k])
    model2, inj2 = lora(seed=1)
    trainer2 = _trainer(tmp_path, inj2, model2)
    opt2 = build_optimizer(trainer.cfg.__class__(optimizer="adamw"), list(L.lora_parameters(inj2)))
    trainer2.load_state(state, inj2, opt2, build_scheduler(trainer.cfg, opt2), gen, rng)
    assert all(torch.equal(p, r) for p, r in zip(params(inj2), raw))
    ema2 = LoraEMA(inj2, 0.98)
    ema2.load_state_dict(trainer2.resumed_ema)
    assert ema2.images == 20 and all(torch.equal(x, y) for x, y in zip(ema2.shadow, trainer.ema.shadow))


def test_data_parallel_replicas_render_with_the_average(tmp_path):
    from rulztrainer.multigpu import DataParallelLoRA

    model, inj = lora()
    replica, rinj = lora(seed=1)
    trainer = _trainer(tmp_path, inj, model)
    trainer.dp = DataParallelLoRA(inj, [(replica, rinj, "cpu")])
    with torch.no_grad():
        for p in params(inj):
            p.normal_()
    trainer.dp.sync_weights()
    trainer.ema.update()
    raw = [p.detach().clone() for p in params(inj)]
    with trainer._averaged(replicas=True):
        assert all(torch.equal(p, s) for p, s in zip(params(rinj), trainer.ema.shadow))
        with trainer._averaged(replicas=True):  # nested (a probe that also saves): no extra swap
            pass
        assert all(torch.equal(p, s) for p, s in zip(params(rinj), trainer.ema.shadow))
    assert all(torch.equal(p, r) for p, r in zip(params(rinj), raw))
    assert all(torch.equal(p, r) for p, r in zip(params(inj), raw))


def test_states_of_an_earlier_run_in_the_folder_leave_the_new_runs_states_alone(tmp_path):
    """A job name used again: the earlier run's state_002000 must not make each new state delete itself."""
    from rulztrainer.trainer import build_optimizer, build_scheduler

    model, inj = lora()
    trainer = _trainer(tmp_path, inj, model)
    trainer.cfg.keep_states = 1
    old = tmp_path / "state_002000"
    old.mkdir()
    (old / "train_state.pt").write_bytes(b"old")
    stale = tmp_path / "state_000250"  # the earlier run's state of the same step: replaced whole
    stale.mkdir()
    (stale / "extra.bin").write_bytes(b"old")
    opt = build_optimizer(trainer.cfg.__class__(optimizer="adamw"), list(L.lora_parameters(inj)))
    sched = build_scheduler(trainer.cfg, opt)
    gen, rng = torch.Generator().manual_seed(0), random.Random(0)
    first = trainer.save_state(250, inj, opt, sched, gen, rng)
    assert first.is_dir() and not (first / "extra.bin").exists() and old.is_dir()
    second = trainer.save_state(500, inj, opt, sched, gen, rng)
    assert second.is_dir() and not first.exists() and old.is_dir()
    assert trainer.status.data["states"] == [str(second)]


# ---------------------------------------------------------------- ema_on_cpu: the average in system memory

def _perturb(inj, k):
    with torch.no_grad():
        for i, p in enumerate(params(inj)):
            p.add_(0.01 * (k + 1) * (i + 1))


def test_cpu_path_equals_default_path_after_varied_updates():
    _, inj = lora()
    a, b = LoraEMA(inj, 0.98), LoraEMA(inj, 0.98, on_cpu=True)
    for k, images in enumerate([1, 3, 2, 1, 4, 1, 2, 5]):
        _perturb(inj, k)
        assert a.update(images) == b.update(images)
    assert a.images == b.images and a.updates == b.updates
    for x, y in zip(a.shadow, b.shadow):  # (b.shadow waits for the last update)
        assert torch.allclose(x, y, atol=1e-6, rtol=0)


def test_cpu_path_sync_state_round_trip_and_applied():
    _, inj = lora()
    ema = LoraEMA(inj, 0.9, on_cpu=True)
    _perturb(inj, 0)
    ema.update(2)
    ema.sync()
    ema.sync()  # nothing pending: a no-op
    sd = ema.state_dict()
    assert all(not t.is_pinned() and t.data_ptr() != s.data_ptr() for t, s in zip(sd["shadow"].values(), ema._shadow))
    other = LoraEMA(inj, 0.9, on_cpu=True)
    other.load_state_dict(sd)
    assert all(torch.equal(x, y) for x, y in zip(other.shadow, ema.shadow))
    raw = [p.detach().clone() for p in params(inj)]
    _perturb(inj, 3)
    raw = [p.detach().clone() for p in params(inj)]
    ema.update()  # in flight while applied() starts: applied() must wait for it
    with ema.applied():
        assert all(torch.equal(p, s) for p, s in zip(params(inj), ema._shadow))
        with pytest.raises(RuntimeError):
            ema.update()
    assert all(torch.equal(p, r) for p, r in zip(params(inj), raw))
    ema.reset()
    assert ema.images == 0 and all(torch.equal(s, p) for s, p in zip(ema.shadow, params(inj)))
    assert ema.nbytes() == sum(p.numel() * 4 for p in params(inj))


def test_cpu_path_job_failure_in_thread(monkeypatch):
    _, inj = lora()
    ema = LoraEMA(inj, 0.9, on_cpu=True)

    def boom(*a, **k):
        raise RuntimeError("lerp failed")

    monkeypatch.setattr(torch, "_foreach_lerp_", boom)
    ema.update()
    with pytest.raises(RuntimeError, match="lerp failed"):
        ema.sync()
    with pytest.raises(RuntimeError, match="lerp failed"):
        _ = ema.shadow  # still failed: not silently carried on


def test_cpu_thread_is_daemon():
    import threading

    _, inj = lora()
    ema = LoraEMA(inj, 0.9, on_cpu=True)
    ema.update()
    ema.sync()
    assert [t for t in threading.enumerate() if t.name == "ema-cpu" and t.daemon]


def test_cpu_close_ends_the_thread_after_the_update_in_flight():
    """close() (the end of a run) lets the queued update finish, ends the thread and waits for it; the average stays
    readable and a later update starts a new thread."""
    _, inj = lora()
    ema = LoraEMA(inj, 0.9, on_cpu=True)
    ref = LoraEMA(inj, 0.9)
    with torch.no_grad():
        for p in params(inj):
            p.add_(0.5)
    ema.update()
    ref.update()
    thread = ema._thread
    assert thread is not None and thread.is_alive()
    assert ema.close() is True
    assert not thread.is_alive()
    assert all(torch.allclose(a, b.cpu()) for a, b in zip(ema.shadow, ref.shadow))
    assert ema.close() is True  # (again: nothing to do)
    ema.update()
    assert ema._thread is not None and ema._thread is not thread and ema._thread.is_alive()
    assert ema.close() is True


def test_cpu_worker_lets_a_finished_job_go_before_its_result():
    """The worker drops a job before it hands over the result, so nothing of it is left once sync() returns. A job
    holds its update's CUDA events, and torch destroys an event with the GIL released: held until the wake-up that
    ends the run (the finalizer at Python's exit), that raced Python's shutdown and aborted finished runs (exit -6)."""
    import concurrent.futures
    import queue
    import threading
    import weakref

    from rulztrainer.ema import _worker

    class Held:
        pass

    def make(h):
        def job():
            return h is not None
        return job

    held = Held()
    gone = weakref.ref(held)
    jobs = queue.Queue()
    thread = threading.Thread(target=_worker, args=(jobs,), daemon=True)
    thread.start()
    fut = concurrent.futures.Future()
    jobs.put((fut, make(held)))
    del held
    assert fut.result(timeout=10) is True
    assert gone() is None  # (at once: the job went before its result)
    failing = concurrent.futures.Future()

    def fails():
        raise RuntimeError("lerp failed")

    jobs.put((failing, fails))
    with pytest.raises(RuntimeError, match="lerp failed"):
        failing.result(timeout=10)  # (a failure still reaches sync())
    jobs.put(None)
    thread.join(5)
    assert not thread.is_alive()


def test_cpu_close_keeps_a_failed_update_for_shadow(monkeypatch):
    _, inj = lora()
    ema = LoraEMA(inj, 0.9, on_cpu=True)

    def boom(*a, **k):
        raise RuntimeError("lerp failed")

    monkeypatch.setattr(torch, "_foreach_lerp_", boom)
    ema.update()
    assert ema.close() is True  # (closing never raises the update's error)
    with pytest.raises(RuntimeError, match="lerp failed"):
        _ = ema.shadow


def test_trainer_run_ends_the_average_thread(monkeypatch):
    """Trainer.run()'s finally closes the weight average, also when the run failed."""
    from rulztrainer import trainer as T

    closed = []

    class FakeEMA:
        def close(self):
            closed.append(True)
            return True

    for fail in (False, True):
        t = T.Trainer.__new__(T.Trainer)
        t.ema = FakeEMA()
        t.block_swap = None

        def _run(fail=fail):
            if fail:
                raise RuntimeError("boom")

        t._run = _run
        for name in ("_close_probe_worker", "_close_remote", "_save_after_crash", "_save_history"):
            monkeypatch.setattr(t, name, lambda *a, **k: None, raising=False)

        class Status:
            def update(self, **k):
                pass

        t.status = Status()
        if fail:
            with pytest.raises(RuntimeError, match="boom"):
                t.run()
        else:
            t.run()
    assert closed == [True, True]


def test_placement_rule():
    from rulztrainer.ema import EMA_CPU_MIN_BYTES, EMA_CPU_MIN_BYTES_SWAP, ema_placement

    small, mid, big = 10 * 2**20, 100 * 2**20, 800 * 2**20
    assert not ema_placement("auto", small)[0] and not ema_placement("auto", mid)[0]
    assert ema_placement("auto", big)[0] and ema_placement("auto", EMA_CPU_MIN_BYTES)[0]
    assert not ema_placement("auto", small, swaps_blocks=True)[0]
    assert ema_placement("auto", mid, swaps_blocks=True)[0] and ema_placement("auto", EMA_CPU_MIN_BYTES_SWAP, True)[0]
    assert ema_placement("on", small)[0] and not ema_placement("off", big)[0]
    assert not ema_placement("on", big, cuda=False)[0]  # weights not on a GPU: nothing to gain
    assert "256" in ema_placement("auto", big)[1]


def test_config_ema_on_cpu():
    from rulztrainer.config import TrainConfig

    for v in ("auto", "on", "off"):
        TrainConfig(ema_on_cpu=v).validate()
    with pytest.raises(ValueError, match="ema_on_cpu"):
        TrainConfig(ema_on_cpu="maybe").validate()
    d = TrainConfig().to_dict()
    d.pop("ema_on_cpu")
    assert TrainConfig.from_dict(d).ema_on_cpu == "auto"
    cfg, missing, _ = TrainConfig.parse_report("job_name: x\n")
    assert cfg.ema_on_cpu == "auto" and "ema_on_cpu" in missing


def test_trainer_make_ema_uses_the_rule(monkeypatch):
    from rulztrainer.config import TrainConfig
    from rulztrainer.trainer import Trainer

    _, inj = lora()
    t = Trainer.__new__(Trainer)
    t.race_parallel, t.replicas, t.block_swap = False, [None], None
    assert not t._make_ema(TrainConfig(ema_on_cpu="on"), inj).on_cpu  # CPU weights: no gain, stays where it is
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert t._make_ema(TrainConfig(ema_on_cpu="on"), inj).on_cpu
    assert not t._make_ema(TrainConfig(ema_on_cpu="auto"), inj).on_cpu  # tiny shadow
    t.block_swap = object()
    assert not t._make_ema(TrainConfig(ema_on_cpu="auto"), inj).on_cpu  # still under 32 MiB
    assert not t._make_ema(TrainConfig(ema_on_cpu="on"), inj, allow_cpu=False).on_cpu  # a race keeps the card


def test_runplan_counts_the_average_off_the_card():
    from rulztrainer import runplan

    from rulztrainer.config import TrainConfig

    base = dict(model_arch="moss_image", network_type="lokr", lokr_factor=8)
    try:
        gb = {m: runplan.adapter_gb(TrainConfig(**base, ema_on_cpu=m)) for m in ("on", "off", "auto")}
    except Exception as e:  # pragma: no cover
        pytest.skip(f"plan cannot build the model here: {e}")
    if gb["off"] == 0:
        pytest.skip("plan cannot count this family here")
    n = gb["off"] * 1e9 / runplan.bytes_per_param("adamw", True)
    assert gb["on"] == pytest.approx(n * runplan.bytes_per_param("adamw", False) / 1e9)
    assert gb["on"] < gb["off"]
    big = n * 4 >= 256 * 2**20
    assert (gb["auto"] == gb["on"]) == big


def test_runplan_auto_threshold_with_a_big_adapter_and_block_swap():
    from rulztrainer import runplan
    from rulztrainer.config import TrainConfig

    kw = dict(model_arch="moss_image", lora_rank=2048)
    big = {m: runplan.adapter_gb(TrainConfig(**kw, ema_on_cpu=m)) for m in ("on", "off", "auto")}
    if big["off"] == 0:
        pytest.skip("plan cannot count this family here")
    assert big["auto"] == big["on"] < big["off"]  # far above 256 MiB
    kw = dict(model_arch="moss_image", lora_rank=16)  # a small shadow stays on the card unless blocks are swapped
    small = runplan.adapter_gb(TrainConfig(**kw, ema_on_cpu="auto"))
    assert small == runplan.adapter_gb(TrainConfig(**kw, ema_on_cpu="off"))
    assert runplan.adapter_gb(TrainConfig(**kw, ema_on_cpu="on")) < small
