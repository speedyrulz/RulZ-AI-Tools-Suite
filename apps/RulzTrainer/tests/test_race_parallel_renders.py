"""A race side by side: a probe, samples or a sweep of one configuration must not touch what the others train. A model
copy's LoRA wrappers carry the parameters of the configuration that trains there (the same storage), so loading another
one's weights for a render must not copy into them. The races here run the real training loop on a tiny model with
stand-in GPUs (every copy on the CPU), once as they are and once with nothing loaded for the renders."""
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import livereq  # noqa: E402
from rulztrainer import race as R  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.race_parallel import RaceParallelMixin  # noqa: E402
from test_race_parallel import _lane_setup, stubbed  # noqa: E402, F401  (stubbed: the fixture)
from test_run_safety import _job, _prepare, rig  # noqa: E402, F401  (rig: the fixture)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return torch.equal(a, b) if torch.is_tensor(a) else a == b


def _copy(x):
    if isinstance(x, dict):
        return {k: _copy(v) for k, v in x.items()}
    return x.detach().clone() if torch.is_tensor(x) else x


def _view(view, names=None) -> dict:
    return {f"{n}.{part}": t.detach().clone() for n, m in view.items() if names is None or n in names
            for part, t in m.adapter_params().items()}


def _state(v) -> dict:
    """What a configuration trains with: its parameters, its weight average and its optimizer's state."""
    ema = v.state["ema"]
    return {"weights": _copy(v.weights), "average": [] if ema is None else [s.clone() for s in ema.shadow],
            "optimizer": [_copy(st) for st in v.state["optimizer"].state.values()]}


def _own_storage_on_a_move(monkeypatch):
    """A move between a GPU and system memory makes new tensors. Here both are the CPU, where it would not."""
    real = R.Variant.move_master

    def move(self, device):
        real(self, device)
        for parts in self.weights.values():
            for p in parts.values():
                p.data = p.data.clone()

    monkeypatch.setattr(R.Variant, "move_master", move)


def _run(cfg, monkeypatch, renders: bool) -> dict:
    """A whole race. Returns each configuration's state as each of its steps begins and at the end, the files the race
    wrote, and per probe and sample round whether every model copy carried the weights the round is named after."""
    seen = {"steps": {}, "own": {}, "files": {}}
    with monkeypatch.context() as mp:
        mp.setattr(T.Trainer, "_check_face_scoring", lambda self: None)  # (no face libraries here)
        mp.setattr(T, "free_cuda", lambda: None)  # (a garbage collection per render: most of the test's time)
        _own_storage_on_a_move(mp)
        real_step, real_samples = RaceParallelMixin._rp_step, T.Trainer.sample_images
        trained = {}  # each configuration's weights as saves and renders use them, right after its last step

        def step(self, lanes):
            for v, _ in lanes:
                seen["steps"][v.name, v.state["step"]] = _state(v)
            real_step(self, lanes)
            for v, _ in lanes:
                trained[v.name] = _view(v.view(use_average=True))
            if lanes[0][0].state["step"] == 1:  # the buttons, while the first wave trains
                for what in livereq.FILES:
                    livereq.ask(self.job_dir, what)

        def note(self, kind, at):
            v = self.race.active
            seen["own"][kind, v.name, at] = [_same(_view(w, v.names), trained[v.name]) for _, w, _ in self.replicas]

        def probe(self, model, at, optimizer, scheduler, injected):
            note(self, "probe", at)
            face = 40.0 + 10 * "abcd".index(self.race.active.name)  # the last one wins, the first leaves first
            return self._probe_finish(at, face, None, [], None, "0s", optimizer, scheduler, injected)

        def samples(self, model, at):
            note(self, "sample", at)
            return real_samples(self, model, at)

        mp.setattr(RaceParallelMixin, "_rp_step", step)
        mp.setattr(T.Trainer, "_run_probe", probe)
        mp.setattr(T.Trainer, "sample_images", samples)
        if not renders:
            mp.setattr(RaceParallelMixin, "_rp_load_render", lambda self, v: None)
        tr = T.Trainer(cfg)
        tr.run()
    win = next(v for v in tr.race.variants if v.alive)
    seen["steps"][win.name, "end"] = _state(win)
    seen["files"] = {p.name.removeprefix(cfg.job_name): load_file(str(p)) for p in _job(cfg).glob("*.safetensors")}
    seen["winner"] = json.loads((_job(cfg) / "race.json").read_text(encoding="utf-8"))["winner"]
    return seen


@pytest.mark.parametrize("lanes, average, ranks, dora", [
    (2, 0.98, (2, 2), False), (2, 0.0, (2, 2), False), (4, 0.98, (2, 2, 2, 2), False), (4, 0.0, (2, 2, 2, 2), False),
    (3, 0.98, (2, 3, 4), True)],  # (ranks of their own: DoRA's magnitudes still have one shape)
    ids=["two", "two, no average", "four", "four, no average", "three ranks with DoRA"])
def test_no_configuration_trains_on_from_anothers_weights(rig, monkeypatch, lanes, average, ranks, dora):
    cfg, _, _ = rig
    names = "abcd"[:lanes]
    cfg = dataclasses.replace(
        cfg, race=True, race_parallel=True, multi_gpu="data_parallel", devices=",".join(["cpu"] * lanes),
        race_configs=[{"name": n, "learning_rate": 1e-3 * (i + 1), "lora_rank": r, "lora_alpha": r}
                      for i, (n, r) in enumerate(zip(names, ranks))],
        dora=dora, lora_ema=average, steps=9, probe_every=2, race_warmup_probes=1, race_drop_margin=0.0, save_every=3,
        sample_every=3, sample_prompts=["a cat"], sample_before_training=False, face_refs=["ref.png"],
        probe_face_prompt="a face", probe_at_start=False, likeness_patience=0)
    _prepare(cfg)
    plain = _run(dataclasses.replace(cfg, job_name="plain"), monkeypatch, renders=False)
    got = _run(cfg, monkeypatch, renders=True)
    assert got["winner"] == plain["winner"] == names[-1]
    assert got["steps"].keys() == plain["steps"].keys() and len(got["steps"]) > 2 * lanes
    changed = [k for k in got["steps"] if not _same(got["steps"][k], plain["steps"][k])]
    assert not changed  # (configuration, its step) where it did not train on from its own weights
    assert ("probe", names[1], 4) in got["own"] and ("sample", names[1], 1) in got["own"]  # (the button's round)
    assert ("sample", names[1], 3) in got["own"] and ("sample", names[-1], 9) in got["own"]  # a scheduled one, the last
    assert all(all(copies) for copies in got["own"].values()), got["own"]  # each round shows its own LoRA
    assert f"_{names[1]}_000001.safetensors" in got["files"] and f"_{names[0]}_dropped.safetensors" in got["files"]
    assert got["files"].keys() == plain["files"].keys()
    assert [f for f in got["files"] if not _same(got["files"][f], plain["files"][f])] == []


def test_the_first_region_sweeps_leave_every_configurations_start_as_it_was(stubbed, monkeypatch):
    """A race over seeds: each configuration's first sweep comes before it trains, with the others already placed."""
    fake, variants, _ = _lane_setup(n_replicas=3)
    read, sweep = {}, SimpleNamespace(due=lambda step: True)
    for name in ("_rp_bound", "_rp_view", "_rp_load_render", "_rp_first_sweeps", "_rp_sweep"):
        setattr(fake, name, getattr(RaceParallelMixin, name).__get__(fake))
    for k in ("cfg", "controller", "ema", "loss_watch", "batcher", "batch_iter", "curriculum_w", "all_items", "id_loss"):
        setattr(fake, k, None)
    fake.ts_logit_shift = 0.0
    fake._side_job = lambda what, job: job()
    fake._race_sweep_run = lambda v, model, step: read.update(
        {v.name: [_view(w) for _, w, _ in fake.replicas]})
    lanes = []
    for i, v in enumerate(variants):
        v.rank, v.alpha = 4, 4.0
        v.init_lora(fake.race.wrappers, seed=i)
        v.build_master("cpu")
        v.started, v.state = False, {"step": 0, "sweep": sweep}
        lanes.append((v, [i]))
    start = {v.name: _view(v.view()) for v in variants}
    assert not _same(start["a"], start["b"])
    fake._race_start_variant = lambda v: setattr(v, "started", True)
    fake._rp_place(lanes)
    assert list(read) == ["a", "b", "c"]
    for i, v in enumerate(variants):
        assert all(_same(w, start[v.name]) for w in read[v.name])  # the sweep read this configuration on every copy
        assert _same(_view(v.view()), start[v.name])
        for part, p in fake.replicas[i][1]["lin"].adapter_params().items():  # its copy carries its parameters again
            assert p.data_ptr() == v.weights["lin"][part].data_ptr()
