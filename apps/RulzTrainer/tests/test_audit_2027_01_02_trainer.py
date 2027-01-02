"""Findings of the audit of 2 January 2027 in the trainer: saves, the fine-tune's learning-rate floor, soups, resumed
sweeps, the exclusions file, and settings that were off without the Monitor saying so."""
import contextlib
import dataclasses
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from test_adafactor_backward import _finetune  # noqa: E402
from test_live_requests import press  # noqa: E402,F401
from test_regionsweep import Toy, _items, _probes  # noqa: E402
from test_run_safety import _go, _status, rig  # noqa: E402,F401

from rulztrainer import bodysim, copycheck, facesim, idloss  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import regions as R  # noqa: E402
from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.losswatch import LossWatch  # noqa: E402
from rulztrainer.lrtaper import automagic_floor  # noqa: E402


# ---------------------------------------------------------------- a full fine-tune


@pytest.mark.parametrize("asked", ["save_every", "save now"])
def test_a_best_save_leaves_the_checkpoint_that_waits_for_the_end_of_the_cycle(rig, press, monkeypatch, asked):  # noqa: F811
    cfg, _, scores = rig
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    run = _finetune(cfg, None, "tune", max_grad_norm=0.0, steps=15, save_every=4 if asked == "save_every" else 0)
    run = dataclasses.replace(run, face_refs=["ref.png"], probe_every=2, probe_face_prompt="a face",
                              probe_at_start=False, likeness_patience=0)
    if asked == "save now":
        press[1] = ("save",)
    scores.update({i: (50.0 + i, None) for i in range(2, 16, 2)})  # every probe is a new best
    saves, real = [], T.Trainer._finetune_save
    monkeypatch.setattr(T.Trainer, "_finetune_save", lambda self, s, final, label="": saves.append((s, final, label))
                        or real(self, s, final, label=label))
    tr = _go(run)
    cycle = tr.ft_rotate_steps * len(tr.ft.windows)
    assert cycle == 6 and (4, True, "_best") in saves  # (a best file while the checkpoint waits)
    assert (cycle, False, "") in saves


@pytest.mark.parametrize("opt", ["automagic3", "automagic5", "keel5"])
@pytest.mark.parametrize("start", [1e-4, 1e-5])
def test_the_lr_floor_of_a_fine_tune_is_the_same_in_every_window(opt, start):
    cfg = TrainConfig(finetune=True, optimizer=opt, learning_rate=start, steps=1500, dataset_dir="x")
    t = T.Trainer.__new__(T.Trainer)
    p = torch.nn.Parameter(torch.randn(8, 8))
    t.ft = SimpleNamespace(activate=lambda i: [p], windows=[["a"], ["b"]], cycles=0)
    t.ft_rotate_steps, t.status = 300, SimpleNamespace(update=lambda **k: None)
    floor, prev = automagic_floor(cfg, say=False), None
    for window in range(4):
        _, opt_now, _ = t._finetune_window(cfg, window % 2, window * 300, prev)
        assert opt_now.param_groups[0]["min_lr"] == pytest.approx(floor)
        assert opt_now.param_groups[0]["lr"] == pytest.approx(start if prev is None else floor)
        prev = SimpleNamespace(get_avg_learning_rate=lambda: floor)  # the rate went down to its floor


# ---------------------------------------------------------------- soups and the noise check


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.ModuleDict({"q": L.LoRALinear(torch.nn.Linear(8, 8), 4, 4.0)})])
        self.conv = torch.nn.Conv2d(3, 5, 1)


def _prober():
    net, tr = _Net(), T.Trainer.__new__(T.Trainer)
    tr.replicas = [(net, {}, None)]
    tr.arch = SimpleNamespace(check_lora_file=lambda *a, **k: None, label="Test")
    tr._free_for_rendering = lambda: None
    tr._sampling_slots = lambda *a: contextlib.nullcontext([])
    tr._probe_with = lambda *a, **k: (50.0, None, [], {"face": [50.0]})
    return net, tr


def _lora(path, name, up=8, down=8, conv=False):
    tail = (1, 1) if conv else ()
    save_file({f"diffusion_model.{name}.lora_down.weight": torch.randn(2, down, *tail),
               f"diffusion_model.{name}.lora_up.weight": torch.randn(up, 2, *tail)}, str(path))
    return str(path)


def test_a_lora_of_another_model_is_refused_instead_of_scored_as_the_base_model(tmp_path):
    net, tr = _prober()
    assert tr._soup_probe(net, _lora(tmp_path / "good.safetensors", "layers.0.q"), "soup01")[0] == 50.0
    with pytest.raises(ValueError, match="other.safetensors matches no layer of this Test model"):
        tr._soup_probe(net, _lora(tmp_path / "other.safetensors", "blocks.0.q"), "soup02")
    assert not net.layers[0]["q"].extras


def test_a_scored_lora_leaves_no_conv_layer_behind(tmp_path):
    net, tr = _prober()
    tr._soup_probe(net, _lora(tmp_path / "conv.safetensors", "conv", up=5, down=3, conv=True), "soup01")
    assert not net.__dict__.get("_rz_conv_extras")


@pytest.mark.parametrize("setting", ["soup_files", "noise_files"])
def test_the_run_ends_before_anything_renders_when_a_file_does_not_fit(rig, tmp_path, monkeypatch, setting):  # noqa: F811
    cfg, _, _ = rig
    files = [_lora(tmp_path / f"{n}.safetensors", "no.such.layer") for n in "ab"]
    run = dataclasses.replace(cfg, **{setting: files})
    for stage in ("_soup_stage", "_noise_stage"):
        monkeypatch.setattr(T.Trainer, stage, lambda *a: pytest.fail("the stage began"))
    monkeypatch.setattr(TrainConfig, "validate", lambda self: None)
    with pytest.raises(ValueError, match="a.safetensors matches no layer"):
        _go(run)


# ---------------------------------------------------------------- a sweep state ahead of the training state


def _swept(tmp_path, scores, **kw):
    """A run that swept every 100 steps with these held-out subject scores."""
    tmp_path.mkdir(exist_ok=True)
    sweep = RS.RegionSweep(tmp_path, _probes(1, 1), every=100, patience=3, **kw)
    model = Toy()
    for i, score in enumerate(scores):
        with torch.no_grad():
            model.gain[:, 4:6] = 1.0 - (1.0 - score) ** 0.5  # (Toy: the error is (1 - gain)^2)
        sweep.run(100 * i, float(i), model, "cpu")
    return sweep


def _resume(tmp_path, step, **kw):
    return RS.RegionSweep(tmp_path, _probes(1, 1), every=100, patience=3, resume=True, resume_step=step, **kw)


@pytest.mark.parametrize("step,kept", [(100, 2), (150, 2), (200, 3), (400, 5), (450, 5)])
def test_a_resume_from_an_older_step_forgets_the_sweeps_after_it(tmp_path, step, kept):
    scores = (0.0, 0.1, 0.2, 0.2, 0.2)
    at_the_time = _swept(tmp_path / "then", scores[:kept])
    _swept(tmp_path / "now", scores)
    again = _resume(tmp_path / "now", step)
    for name in ("best", "mark", "since_best", "held_best", "held_flat", "next_step", "base"):
        assert getattr(again, name) == getattr(at_the_time, name), name
    assert all(v["step"] <= step for v in again.latest.values())  # (no picture keeps a reading of a later model)
    assert [r["step"] for r in again.history] == [100 * i for i in range(kept)] and not again.late
    assert not again.due(100 * kept - 1) and again.due(100 * kept)


def test_a_resolution_stage_that_began_after_the_last_kept_sweep_counts_from_zero(tmp_path):
    sweep = _swept(tmp_path, (0.0, 0.1, 0.1), stages=True)
    assert sweep.stage_since == 1
    assert _resume(tmp_path, 200, stages=True).stage_since == 1
    sweep.new_stage(250)
    sweep.run(300, 3.0, Toy(), "cpu")
    again = _resume(tmp_path, 260, stages=True)
    assert (again.stage_after, again.stage_since, again.stage_mark) == (250, 0, None)


def test_a_state_whose_every_sweep_is_later_starts_again(tmp_path):
    sweep = RS.RegionSweep(tmp_path, _probes(1, 1), every=100)
    sweep.run(500, 5.0, Toy(), "cpu")
    again = _resume(tmp_path, 400)
    assert again.late and not again.base and not again.history and again.best is None and again.due(400)


def test_the_trainer_tells_the_sweep_which_step_it_resumes(tmp_path, monkeypatch):
    seen = {}
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(region_sweep_every=1, resume_state="s")
    tr.race_rows, tr.region_watch_off, tr.job_dir = None, "", tmp_path
    tr.batcher, tr.holdout_items = SimpleNamespace(items=_items(tmp_path, 2)), []
    tr._maps_epoch_steps = lambda copies=None: (10, 1)
    monkeypatch.setattr(R, "load_region_map", lambda path: None)
    monkeypatch.setattr(RS, "RegionSweep", lambda *a, **k: seen.update(k) or SimpleNamespace(
        probes=[], sigmas=(), late=False))
    tr._setup_sweep(tr.cfg, 300)
    assert seen["resume"] is True and seen["resume_step"] == 300
    tr.cfg.resume_state = ""
    tr._setup_sweep(tr.cfg, 0)
    assert seen["resume"] is False and seen["resume_step"] is None


# ---------------------------------------------------------------- the exclusions file


def _watch(tmp_path, n=2):
    return LossWatch(TrainConfig(loss_watch=True), _items(tmp_path, n), tmp_path, tmp_path / "excluded.json")


def test_a_damaged_exclusions_file_is_said_and_kept_aside(tmp_path, caplog):
    path = tmp_path / "excluded.json"
    path.write_text('{"other.png": {"caption_ha', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        watch = _watch(tmp_path)
    assert "train again" in caplog.text and str(path) in caplog.text
    next(iter(watch.stats.values())).excluded = True
    watch._save_exclusions()
    assert list(json.loads(path.read_text(encoding="utf-8"))) == [next(iter(watch.stats))]
    aside = list(tmp_path.glob("excluded.unreadable-*.json"))
    assert len(aside) == 1 and "other.png" in aside[0].read_text(encoding="utf-8")


def test_an_exclusions_file_another_program_holds_is_not_written_over(tmp_path, monkeypatch, caplog):
    path = tmp_path / "excluded.json"
    text = json.dumps({"other.png": {"caption_hash": "x", "epoch": 1}})
    path.write_text(text, encoding="utf-8")
    watch, real = _watch(tmp_path), Path.read_text

    def read(self, *a, **k):
        if self == path:
            raise PermissionError("in use")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr("rulztrainer.train_queue.time.sleep", lambda s: None)
    next(iter(watch.stats.values())).excluded = True
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        watch._save_exclusions()
        _watch(tmp_path)
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == text
    assert "could not save the excluded images" in caplog.text and "train again" in caplog.text


def test_no_exclusions_file_says_nothing(tmp_path, caplog):
    _watch(tmp_path)
    assert not caplog.records


# ---------------------------------------------------------------- side_job_error


def _trainer(tmp_path, **cfg):
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg = TrainConfig(cache_dir=str(tmp_path / "c"), **cfg)
    tr.status = T.Status(tmp_path / "status.json")
    tr.race_rows, tr.region_watch_off, tr.devices = None, "", [torch.device("cpu")]
    tr.face_scorer = tr.body_scorer = tr.controller = tr.face_detector = None
    tr._ensure_face_detector = lambda: None
    tr.side_devices = lambda: ["cpu"]
    return tr


def _shown(tr, key="side_job_error"):
    return json.loads(tr.status.path.read_text(encoding="utf-8")).get(key)


def _fail(*a, **k):
    raise OSError("the disk is full")


def test_the_error_of_a_side_job_goes_once_that_job_works_again(tmp_path):
    tr = _trainer(tmp_path)
    tr._side_job("Saving at step 500", _fail)
    assert _shown(tr) == "Saving at step 500: OSError: the disk is full"
    tr._side_job("Training maps at step 600", lambda: None)  # another job that works
    tr._side_job("Saving the training state at step 600", _fail)
    assert "Saving at step 500" in _shown(tr) and "training state at step 600" in _shown(tr)
    tr._side_job("Saving the training state at step 700", lambda: None)
    assert _shown(tr) == "Saving at step 500: OSError: the disk is full"
    tr._side_job("The save at step 750", lambda: None)  # (Save now is a save too)
    assert "side_job_error" not in json.loads(tr.status.path.read_text(encoding="utf-8"))


def test_in_a_race_one_configurations_save_does_not_clear_anothers(tmp_path):
    tr = _trainer(tmp_path)
    tr.race = SimpleNamespace(active=SimpleNamespace(name="a"))
    tr._side_job("Saving at step 2", _fail)
    tr.race.active = SimpleNamespace(name="b")
    tr._side_job("Saving at step 2", lambda: None)
    assert "Saving at step 2" in _shown(tr)
    tr.race.active = SimpleNamespace(name="a")
    tr._side_job("Saving at step 4", lambda: None)
    assert _shown(tr) is None


def test_a_second_failure_of_one_job_replaces_the_first(tmp_path):
    tr = _trainer(tmp_path)
    tr._side_job("Saving at step 500", _fail)
    tr._side_job("Saving at step 1000", _fail)
    assert _shown(tr) == "Saving at step 1000: OSError: the disk is full"


def test_looking_for_samples_that_are_not_in_yet_does_not_clear_their_error(tmp_path):
    tr = _trainer(tmp_path)
    jobs = [SimpleNamespace(out_path=f"{i}.png", shown="", prompt="a cat") for i in range(2)]
    tr._side_job("The samples at step 10", lambda: tr._samples_missing(jobs, ["0.png"], "see the log"))
    assert _shown(tr) == "1 of 2 samples did not render: see the log"  # (not cleared as its own round ends)
    tr._side_job("The samples at step 11", lambda: None)
    assert _shown(tr) == "1 of 2 samples did not render: see the log"
    tr._side_job("The samples at step 20", lambda: tr._samples_missing(jobs, ["0.png", "1.png"], ""))
    assert _shown(tr) is None


def test_the_second_gpus_process_renders_on_after_a_round_that_lost_a_picture():
    """Its trainer is a shell whose status goes nowhere."""
    from rulztrainer.probeworker import _Quiet

    tr = T.Trainer.__new__(T.Trainer)
    tr.status = _Quiet()
    jobs = [SimpleNamespace(out_path="0.png", shown="", prompt="a cat")]
    tr._samples_missing(jobs, [], "no room")
    tr._samples_missing(jobs, ["0.png"], "")
    assert not tr._side_errors


def test_a_probe_error_goes_with_the_next_probe_that_is_scored(rig, monkeypatch):  # noqa: F811
    cfg, _, scores = rig
    monkeypatch.setattr(T.Trainer, "_check_face_scoring", lambda self: None)
    run = dataclasses.replace(cfg, face_refs=["ref.png"], probe_every=2, probe_face_prompt="a face",
                              probe_at_start=False, likeness_patience=0)
    scores.update({4: (50.0, None), 6: (60.0, None)})  # step 2's probe is not there: a KeyError in it
    seen, real = [], T.Trainer._side_job
    monkeypatch.setattr(T.Trainer, "_side_job", lambda self, what, job, fallback=None: (
        real(self, what, job, fallback), seen.append((what, self.status.data.get("side_job_error"))))[0])
    _go(run)
    probes = [err for what, err in seen if what.startswith("The probe at")]
    assert any("The probe at step 2: KeyError" in err for err in probes if err) and probes[-1] is None
    assert "side_job_error" not in _status(run)


# ---------------------------------------------------------------- training_notice: settings that are off


def _analyzed(tr, monkeypatch, counts=None):
    monkeypatch.setattr(R, "analyze_faces", lambda *a, **k: {})
    monkeypatch.setattr(R, "cache_region_maps", lambda *a, **k: dict(counts or {}))
    tr.analyze_dataset([])
    return _shown(tr, "training_notice") or ""


def test_no_person_masks_names_the_weights_that_do_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(bodysim, "SilhouetteScorer", _fail)
    monkeypatch.setattr(bodysim, "available", lambda: (False, "mediapipe is missing"))
    text = _analyzed(_trainer(tmp_path, region_weights=True), monkeypatch)
    assert text.startswith("Off in this run: body_loss_weight, background_loss_weight (mediapipe is missing).")
    assert "start the run again" in text and "attn_localize" not in text
    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "BodyScorer", _fail)
    assert "attn_localize (the disk is full)" in _analyzed(_trainer(tmp_path, attn_localize=True), monkeypatch)


def test_sam_3_alone_failing_is_no_notice_while_mediapipe_makes_the_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(bodysim, "SilhouetteScorer", _fail)
    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "BodyScorer", lambda *a, **k: torch.nn.Module())
    assert _analyzed(_trainer(tmp_path, region_weights=True), monkeypatch) == ""


def test_pictures_whose_mask_failed_are_counted_and_said(tmp_path, monkeypatch):
    from PIL import Image

    items = _items(tmp_path, 2)
    for i, it in enumerate(items):
        Image.new("RGB", (64, 64)).save(it.image)
        it.region_path = tmp_path / f"{i}_regions.safetensors"
    masks = iter([None])  # the first picture shows nobody; the second raises
    counts = R.cache_region_maps(items, TrainConfig(region_weights=True), {}, lambda img: next(masks))
    assert counts == {"face": 0, "person": 0, "none": 2, "mask_failed": 1}
    for it in items:
        it.region_path.unlink()
    assert "mask_failed" not in R.cache_region_maps(items, TrainConfig(region_weights=True), {}, lambda img: None)
    monkeypatch.setattr(bodysim, "SilhouetteScorer", _fail)
    monkeypatch.setattr(bodysim, "available", lambda: (True, ""))
    monkeypatch.setattr(bodysim, "BodyScorer", lambda *a, **k: torch.nn.Module())
    tr = _trainer(tmp_path, region_weights=True)
    assert "1 of 0 training pictures have no person mask" in _analyzed(tr, monkeypatch, counts)


def test_a_picture_parser_that_cannot_start_names_only_what_this_run_asked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "PartsParser", _fail)
    text = _analyzed(_trainer(tmp_path, region_class_weights="hair:2"), monkeypatch)
    assert text.startswith("Off in this run: region_class_weights (the disk is full).") and "held out" not in text
    text = _analyzed(_trainer(tmp_path, region_watch=True, holdout_images=3), monkeypatch)
    assert "region_watch, holdout_images (" in text and "every photo trains" in text
    tr = _trainer(tmp_path)
    tr.race_rows = [("a", TrainConfig(region_watch=True, element_boost=True), {})]
    tr.race_region_dirs = {}
    tr.cfg.race_prep_regions = True
    text = _analyzed(tr, monkeypatch)
    assert "element_boost (" in text and "region_watch" not in text  # (off in a race whatever the parser does)


def test_the_identity_loss_says_when_it_is_off(tmp_path, monkeypatch):
    tr = _trainer(tmp_path, id_loss_weight=0.1)
    tr.arch = SimpleNamespace(grad_vae=lambda v: v)
    monkeypatch.setattr(T, "refuse_without_velocity", lambda *a: None)
    assert tr._make_id_loss() is None and "id_loss_weight (it needs face reference pictures" in _shown(tr, "training_notice")
    tr = _trainer(tmp_path, id_loss_weight=0.1, face_refs=["a.png"])
    assert tr._make_id_loss() is None and "notice on likeness scores" in _shown(tr, "training_notice")
    tr = _trainer(tmp_path, id_loss_weight=0.1, face_refs=["a.png"])
    tr.arch, tr.face_scorer = SimpleNamespace(grad_vae=lambda v: v), SimpleNamespace(model_name="buffalo_l")
    tr._vae_on = lambda d: None
    monkeypatch.setattr(idloss, "build", _fail)
    assert tr._make_id_loss() is None and "id_loss_weight (the disk is full)" in _shown(tr, "training_notice")


@pytest.mark.parametrize("selftrain", [True, False])
def test_a_copy_check_that_cannot_load_says_what_it_no_longer_guards(tmp_path, monkeypatch, selftrain):
    tr = _trainer(tmp_path, selftrain=selftrain, copy_check="on")
    tr.controller, tr.face_scorer, tr._copy_device = object(), object(), lambda: "cpu"
    monkeypatch.setattr(copycheck, "CopyChecker", _fail)
    assert tr._make_copy_checker([SimpleNamespace(image="a.png", category="image")]) is None
    text = _shown(tr, "training_notice")
    assert "copy_check (the disk is full)" in text and ("near copies of training photos" in text) == selftrain


def test_body_alignment_without_its_library_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(bodysim, "available", lambda: (False, "mediapipe is missing"))
    tr = _trainer(tmp_path, body_align=True)
    tr._analyze_bodies([], tmp_path)
    assert "body_align (mediapipe is missing)" in _shown(tr, "training_notice")


def test_a_gold_face_scorer_that_is_off_says_who_picks_the_best(tmp_path, monkeypatch):
    def setup(**cfg):
        tr = _trainer(tmp_path, **cfg)
        tr._setup_gold(types.SimpleNamespace(gold_refs=None, set_gold=lambda e: None))
        return _shown(tr, "training_notice") or ""

    monkeypatch.setattr(idloss, "gold_embedder", _fail)
    monkeypatch.setattr(facesim, "cuda_index", lambda p: None)
    text = setup(face_gold="adaface")
    assert "face_gold, face_gold_select (the disk is full)" in text and "picks the best checkpoint" in text
    text = setup(face_gold="adaface", face_gold_select=False)
    assert "face_gold (the disk is full)" in text and "picks the best" not in text
    monkeypatch.setattr(idloss, "gold_embedder", lambda *a, **k: torch.nn.Module())
    assert "pick other reference pictures" in setup(face_gold="adaface")
    assert setup(face_gold="off") == ""


def test_lora_dropout_is_warned_about_exactly_where_it_changes_nothing(tmp_path, caplog):
    for kind in L.KINDS:
        if kind == "hra":  # (validate refuses it there)
            continue
        torch.manual_seed(0)
        layer = L.LoRALinear(torch.nn.Linear(64, 64), rank=4, alpha=4, dropout=0.5, kind=kind)
        with torch.no_grad():
            for p in layer.adapter_params().values():
                p.add_(torch.randn_like(p) * 0.1)
        layer.train()
        x = torch.randn(8, 64)
        acts = not torch.equal(layer(x), layer(x))
        tr = _trainer(tmp_path, network_type=kind, lora_dropout=0.1)
        tr._note_dropout()
        assert bool(_shown(tr, "training_notice")) == (not acts), kind
    assert "lora_dropout has no effect with network_type loha" in caplog.text
    tr = _trainer(tmp_path, network_type="lokr")
    tr._note_dropout()
    tr.race_rows = [("a", TrainConfig(network_type="lokr", lora_dropout=0.1), {}), ("b", TrainConfig(), {})]
    assert _shown(tr, "training_notice") is None
    tr._note_dropout()
    assert "lokr" in _shown(tr, "training_notice")
