"""The best files (_best, _best_face, _best_body, a person's, _holdout_best) and a dropped race configuration's file
carry the base model, the training keys and the settings a step checkpoint carries (Trainer._save_meta), so a resume
from one knows its layout. Real saves of a tiny model through the training loop (CPU)."""
import contextlib
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from rulztrainer import lora as L
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from rulztrainer.ema import LoraEMA
from rulztrainer.race import Variant
from test_run_safety import _go, _job, rig  # noqa: F401  (rig: the fixture)


def _probed(cfg, scores, **kw):
    """A run of four steps whose probe at step 2 sets every best; a step checkpoint is saved at the same step."""
    scores.update({2: (60.0, 50.0), 4: (20.0, 20.0)})
    return dataclasses.replace(cfg, steps=4, save_every=2, probe_every=2, probe_face_prompt="a face",
                               probe_at_start=False, likeness_patience=0, likeness_normalize=False,
                               likeness_track_best_face=True, likeness_track_best_body=True, lora_blocks="1", **kw)


def _same_weights(a, b):
    a, b = load_file(str(a)), load_file(str(b))
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("ema", [0.0, 0.9])
def test_the_best_files_say_what_the_step_checkpoint_says(rig, ema):  # noqa: F811
    cfg, _, scores = rig
    cfg = _probed(cfg, scores, lora_ema=ema)
    _go(cfg)
    step = _job(cfg) / "job_000002.safetensors"
    want = L.read_metadata(step)
    assert want["ss_steps"] == "2" and ("rulztrainer_ema" in want) == (ema > 0)
    for name, key in (("best", "likeness_best"), ("best_face", "likeness_best_face"),
                      ("best_body", "likeness_best_body")):
        path = _job(cfg) / f"job_{name}.safetensors"
        got = L.read_metadata(path)
        assert {k: got.get(k) for k in want} == want  # everything, the average's note with an average alone
        assert set(got) - set(want) == {key} and float(got[key]) > 0
        assert _same_weights(path, step)  # (and the weights are what the note says)
        assert L.recorded_config(path)["lora_targets"] == ["q"]


def test_a_resume_from_a_best_file_finds_its_layout(rig):  # noqa: F811
    cfg, _, scores = rig
    cfg = _probed(cfg, scores)
    _go(cfg)
    tr = T.Trainer.__new__(T.Trainer)
    layouts = []
    for name in ("job_000002", "job_best"):
        layouts.append(tr._resumed_layout(TrainConfig(resume_from=str(_job(cfg) / f"{name}.safetensors"))))
    assert layouts == [{"lora_targets": ["q"], "lora_blocks": "1"}] * 2


@pytest.mark.parametrize("averaged", [True, False])
def test_the_held_out_and_a_persons_best_file(rig, averaged):  # noqa: F811
    cfg, _, _ = rig
    cfg = dataclasses.replace(cfg, steps=2, lora_ema=0.9)
    tr = _go(cfg)
    want = tr._save_meta(7)
    assert want["rulztrainer_ema"] == "0.9"
    # (averaged False: the caller has put the scored average in the weights)
    with contextlib.nullcontext() if averaged else tr._averaged():
        tr._save_holdout_best(tr.injected, 7, 0.4321, averaged=averaged)
    got = L.read_metadata(_job(cfg) / "job_holdout_best.safetensors")
    assert {k: got.get(k) for k in want} == want and got["holdout_best"] == "0.4321"
    assert _same_weights(_job(cfg) / "job_holdout_best.safetensors", _job(cfg) / "job.safetensors")
    with tr._averaged():  # (as _probe_finish_people runs)
        tr._save_likeness_best(tr.injected, 7, "job_best_anna.safetensors",
                               {"likeness_best": "61.00", "likeness_person": "anna"})
    got = L.read_metadata(_job(cfg) / "job_best_anna.safetensors")
    assert {k: got.get(k) for k in want} == want
    assert got["likeness_person"] == "anna" and got["likeness_best"] == "61.00"


@pytest.mark.parametrize("own_average", [True, False])
@pytest.mark.parametrize("finished", [True, False])
def test_a_dropped_race_configuration_records_its_own_settings(rig, own_average, finished):  # noqa: F811
    """The configuration that trains now is another one: its settings, name and average are not the dropped one's."""
    cfg, _, _ = rig
    tr = _go(dataclasses.replace(cfg, steps=2, lora_ema=0.0 if own_average else 0.9))
    base = tr.cfg
    names = list(tr.injected)
    a = Variant(0, "A", base, {}, names)
    vcfg = dataclasses.replace(base, learning_rate=5e-4, lora_rank=4, lora_alpha=1.0, lora_blocks="0-1",
                               lora_ema=0.8 if own_average else 0.0)
    v = Variant(1, "B", vcfg, {"learning_rate": 5e-4, "lora_rank": 4}, names)
    v.init_lora(tr.injected, 1)
    v.state = {"step": 3, "ema": None}
    if own_average:
        v.state["ema"] = LoraEMA(v.view(), 0.8)
    tr.race = SimpleNamespace(base_cfg=base, active=a, schedule=SimpleNamespace(
        finished={1} if finished else set(), manual=set(), stale=set(), drifted=set(), dropped={1: 1}, patience=1,
        drift_probes=1))
    tr.race_parallel = False
    tr._race_sweep_publish = lambda *k, **kw: None
    tr._race_drop(v)
    path = _job(cfg) / f"job_B_{'final' if finished else 'dropped'}.safetensors"
    got, recorded = L.read_metadata(path), L.recorded_config(path)
    assert got["ss_base_model"] == T.base_model_name(base) and got["ss_steps"] == "3" and got["ss_blocks"] == "0-1"
    assert got["ss_network_dim"] == "4" and got["ss_network_alpha"] == "1.0"
    assert float(got["ss_learning_rate"]) == 5e-4 and got["rulztrainer_race"].startswith("B: ")
    assert recorded["learning_rate"] == 5e-4 and recorded["lora_rank"] == 4 and recorded["lora_targets"] == ["q"]
    assert got.get("rulztrainer_ema") == ("0.8" if own_average else None)  # its own average, not the active one's
    assert str(tr.job_dir) not in json.dumps(got)  # (no path, as in every file)
