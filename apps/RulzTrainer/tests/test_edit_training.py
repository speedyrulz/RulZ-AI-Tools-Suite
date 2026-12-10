"""CPU checks for the edit-forward plumbing."""
import pytest
import torch

from rulztrainer.archs import Arch, FiboArch
from rulztrainer.config import TrainConfig
from rulztrainer.fibo.sampler import sample
from rulztrainer.trainer import Trainer
from rulztrainer.runplan import check_edit_settings


def test_has_edit_data():
    assert not TrainConfig().has_edit_data()
    assert TrainConfig(datasets=[{"path": "pictures", "control_dir": "control"}]).has_edit_data()


def test_non_fibo_rejects_refs():
    with pytest.raises(ValueError, match="reference latents"):
        Arch().model_kwargs(torch.zeros(1))
    refs = torch.zeros(1)
    assert FiboArch.model_kwargs(None, refs)["context_latents"] == [refs]


def test_missing_refs_fails_closed():
    trainer = object.__new__(Trainer)
    trainer.cfg = TrainConfig(datasets=[{"path": "pictures", "control_dir": "control"}])
    with pytest.raises(RuntimeError, match="missing reference"):
        trainer._forward(None, None, None, None, None, None)


def test_sampler_supplies_both_branches():
    class Model:
        latent_channels = 128
        def __init__(self):
            self.calls = []
        def __call__(self, x, t, embeds, mask, **kw):
            self.calls.append(kw)
            return torch.zeros_like(x)
    model = Model()
    ref = torch.ones(1, 128, 2, 2)
    sample(model, torch.zeros(1, 1, 1), torch.ones(1, 1), torch.zeros(1, 1, 1), torch.ones(1, 1),
           width=32, height=32, steps=1, cfg=2, device="cpu", context_latents=ref)
    assert len(model.calls) == 2
    assert all(torch.equal(call["context_latents"][0].float(), ref) for call in model.calls)


@pytest.mark.parametrize("setting,value,message", [
    ("race", True, "race"), ("race_follow", True, "relay"),
    ("race_configs", [{"name": "a"}], "race_configs"), ("finetune", True, "finetune"),
    ("id_loss_weight", 0.1, "id_loss_weight"), ("region_weights", True, "region-weighted"),
    ("region_sweep_every", 1, "region_sweep_every"), ("training_maps", True, "training_maps"),
    ("isolation", True, "isolation"), ("train_frames", 2, "train_frames"),
    ("sample_async", True, "sample_async"), ("probe_async", True, "probe_async"),
    ("attn_localize", True, "attn_localize"),
    ("remote_render", "auto", "remote_render"), ("reward_steps", 1, "reward_steps"),
    ("selftrain", True, "selftrain"),
    ("resolution_step_up", True, "resolution_step_up"),
])
def test_edit_settings_refused(setting, value, message):
    cfg = TrainConfig(datasets=[{"path": "pictures", "control_dir": "control"}], remote_render="off")
    setattr(cfg, setting, value)
    with pytest.raises(ValueError, match=message):
        check_edit_settings(cfg)


def test_edit_settings_allow_basic_run():
    cfg = TrainConfig(datasets=[{"path": "pictures", "control_dir": "control"}])
    edit_run_settings(cfg)  # (remote_render auto, the default, is turned off here rather than refused)
    check_edit_settings(cfg)


# ---------------------------------------------------------------- 4.22.0: the edit run end to end, on the CPU

import inspect  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from rulztrainer import checkrun  # noqa: E402
from rulztrainer.dataset import Item  # noqa: E402
from rulztrainer.fibo.model import FiboTransformer  # noqa: E402
from rulztrainer.runplan import EDIT_PROBES_NOTE, edit_run_settings  # noqa: E402
from rulztrainer.trainer import SampleSlot, _Board, edit_sample_pairs  # noqa: E402

TINY = dict(dim=64, n_layers=4, n_refiner_layers=1, n_heads=2, cap_feat_dim=48, injection_layer_ids=(1, 3),
            perceiver_num_layers=1, min_num_gist_tokens=4, max_num_gist_tokens=8, gist_step=2, gist_min_text_len=4,
            gist_max_text_len=16, axes_dims=(8, 12, 12), axes_lens=(64, 32, 32))


def edit_cfg(tmp_path=None, **kw):
    path = str(tmp_path / "pictures") if tmp_path is not None else "pictures"
    return TrainConfig(model_arch="fibo2", datasets=[{"path": path, "control_dir": "control"}], **kw)


def test_forward_with_context_latents_keeps_the_shape_and_reads_the_context():
    torch.manual_seed(0)
    m = FiboTransformer(**TINY).to(torch.bfloat16).eval()
    x = torch.randn(1, 128, 4, 4).to(torch.bfloat16)
    enc = torch.randn(1, 3, 9, 48).to(torch.bfloat16)
    t = torch.tensor([500.0])
    a, b = torch.randn(1, 128, 4, 4).to(torch.bfloat16), torch.randn(1, 128, 4, 4).to(torch.bfloat16)
    arch = FiboArch()
    with torch.no_grad():
        plain = m(x, t, enc, None)
        with_a = m(x, t, enc, None, **arch.model_kwargs(a))
        with_a2 = m(x, t, enc, None, **arch.model_kwargs(a))
        with_b = m(x, t, enc, None, **arch.model_kwargs(b))
    assert with_a.shape == x.shape == plain.shape
    assert torch.equal(with_a, with_a2)
    assert not torch.equal(with_a, with_b) and not torch.equal(with_a, plain)


def test_edit_forward_gradient_checkpointing():
    torch.manual_seed(1)
    model = FiboTransformer(**TINY).train()
    x = torch.randn(1, 128, 4, 4)
    enc = torch.randn(1, 3, 9, 48)
    t = torch.tensor([500.0])
    context = [torch.randn_like(x)]
    plain = model(x, t, enc, None, context_latents=context).detach()
    model.gradient_checkpointing = True
    actual = model(x, t, enc, None, context_latents=context)
    torch.testing.assert_close(actual, plain, rtol=1e-5, atol=1e-6)
    loss = actual.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in model.parameters() if p.requires_grad)


def test_a_default_fibo_edit_run_passes_preflight(tmp_path):
    cfg = edit_cfg(tmp_path)
    assert cfg.remote_render == "auto" and cfg.parallel_jobs  # defaults the run turns off rather than refuses
    notes = edit_run_settings(cfg)
    assert notes[0] == EDIT_PROBES_NOTE and cfg.remote_render == "off"
    check_edit_settings(cfg)
    cfg.validate()


def test_data_parallel_edit_run_turns_parallel_jobs_off(tmp_path):
    cfg = edit_cfg(tmp_path, multi_gpu="data_parallel")
    notes = edit_run_settings(cfg)
    assert not cfg.parallel_jobs and any("parallel_jobs is off" in n for n in notes)
    check_edit_settings(cfg)


def test_a_run_without_control_dir_is_left_alone():
    cfg = TrainConfig(probe_every=25, face_refs=["a.png"])
    assert edit_run_settings(cfg) == [] and cfg.probe_every == 25 and cfg.remote_render == "auto"


@pytest.mark.parametrize("setting,value,message", [
    ("race", True, "race"), ("finetune", True, "finetune"), ("id_loss_weight", 0.1, "id_loss_weight"),
    ("region_weights", True, "region-weighted"), ("region_class_weights", "face=2", "region-weighted"),
    ("region_sweep_every", 1, "region_sweep_every"), ("holdout_images", 2, "holdout_images"),
    ("training_maps", True, "training_maps"), ("isolation", True, "isolation"), ("train_frames", 2, "train_frames"),
    ("sample_async", True, "sample_async"), ("probe_async", True, "probe_async"),
    ("reward_steps", 1, "reward_steps"), ("selftrain", True, "selftrain"),
    ("resolution_step_up", True, "resolution_step_up"),
])
def test_kept_refusals_fire_after_the_edit_settings(setting, value, message):
    cfg = edit_cfg()
    setattr(cfg, setting, value)
    edit_run_settings(cfg)
    with pytest.raises(ValueError, match=message):
        check_edit_settings(cfg)


def test_probes_are_off_for_an_edit_run(caplog):
    cfg = edit_cfg(probe_every=25, face_refs=["face.png"], body_refs=["body.png"], probe_face_prompt="a face",
                   likeness_patience=3, likeness_curriculum=True, block_audit_every=2, crop_augment="face")
    with caplog.at_level("INFO"):
        for note in edit_run_settings(cfg):
            logging.getLogger("rulztrainer.trainer").info("%s", note)
    assert caplog.text.count(EDIT_PROBES_NOTE) == 1
    assert cfg.probe_every == 0 and cfg.face_refs == [] and cfg.body_refs == [] and not cfg.probe_face_prompt
    assert cfg.likeness_patience == 0 and not cfg.likeness_curriculum and cfg.block_audit_every == 0
    assert cfg.crop_augment == "none"
    trainer = object.__new__(Trainer)
    trainer.cfg = cfg
    trainer.face_detector = None
    assert trainer._make_face_scorer() is None and trainer._make_body_scorer() is None
    assert trainer._make_controller([]) is None
    assert not trainer._needs_face_analysis()


def _item(tmp_path, name, w=512, h=512, ref=True, **kw):
    return Item(image=tmp_path / f"{name}.png", caption=f"edit {name}", width=w, height=h,
                latent_path=tmp_path / f"{name}.lat", latent_flip_path=None,
                text_path=tmp_path / f"{name}_{w}x{h}_text.safetensors",
                ref=(tmp_path / "control" / f"{name}.png") if ref else None,
                ref_latent_path=(tmp_path / f"{name}_ref_{w}x{h}.safetensors") if ref else None, **kw)


def test_edit_sample_pairs_are_stable_and_unique(tmp_path):
    items = [_item(tmp_path, "c"), _item(tmp_path, "a", 384, 384), _item(tmp_path, "a"), _item(tmp_path, "b"),
             _item(tmp_path, "a", category="face_crop"), _item(tmp_path, "d", reg=True),
             _item(tmp_path, "e", ref=False), _item(tmp_path, "f", pair_side="left"), _item(tmp_path, "g")]
    first = edit_sample_pairs(items)
    assert [Path(it.image).stem for it in first] == ["a", "b", "c"]
    assert first[0].width == 512 and first[0].category == "image"  # a picture's largest training size
    for seed in range(5):
        shuffled = list(items)
        random.Random(seed).shuffle(shuffled)
        assert [(str(it.image), it.width) for it in edit_sample_pairs(shuffled)] == \
               [(str(it.image), it.width) for it in first]
    every = edit_sample_pairs(items, n=10)
    assert [Path(it.image).stem for it in every] == ["a", "b", "c", "g"]  # one each, no crops / reg / pairs
    assert len({str(it.image) for it in every}) == len(every)


class _Status:
    def __init__(self):
        self.data = {"samples": []}

    def update(self, **kw):
        self.data.update(kw)


class _FakeArch:
    """Records what the sampler is called with; one 'latent' channel set per job."""
    supports_video = False

    def __init__(self):
        self.calls = []

    def pad_embeds(self, rows):
        return torch.stack(rows), torch.ones(len(rows), rows[0].shape[0], dtype=torch.bool)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        self.calls.append({"pos": pos_e.clone(), **kw})
        return torch.zeros(1, 4, 2, 2)

    def decode_latents(self, vae, lat):
        return torch.zeros(1, 3, 8, 8)


def _edit_trainer(tmp_path, prompts=()):
    from rulztrainer.dataset import text_cache_path

    cfg = edit_cfg(tmp_path, sample_prompts=list(prompts), sample_steps=5, sample_cfg=3.0, sample_seed=7,
                   cache_dir=str(tmp_path / "cache"))
    trainer = object.__new__(Trainer)
    trainer.cfg, trainer.arch, trainer.status = cfg, _FakeArch(), _Status()
    trainer.job_dir, trainer.race, trainer.sample_graphs = tmp_path / "job", None, set()
    trainer.job_dir.mkdir()
    pairs = [_item(tmp_path, n) for n in ("b", "a")]
    for k, it in enumerate(pairs):
        save_file({"embeds": torch.full((3, 4), float(k + 1))}, str(it.text_path))
        save_file({"latent": torch.full((128, 2, 2), float(k + 10))}, str(it.ref_latent_path))
    for p in prompts:
        path = text_cache_path(cfg, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"embeds": torch.zeros(3, 4)}, str(path))
    trainer.edit_pairs = edit_sample_pairs(pairs)
    return trainer


def test_edit_sample_render_passes_context_latents(tmp_path):
    trainer = _edit_trainer(tmp_path, prompts=["a lighthouse"])
    assert trainer._samples_on()
    jobs = trainer._sample_jobs(0)  # (step 0: the first-step samples take the same path)
    assert [j.context_path for j in jobs] == [None] + [it.ref_latent_path for it in trainer.edit_pairs]
    names = [j.out_path.name for j in jobs]
    assert names == ["step000000_0.png", "edit_a_step000000_1.png", "edit_b_step000000_2.png"]
    import re
    assert all(re.search(r"step(\d{6})_(\d+)\.png$", n) for n in names)  # the Monitor's sample pattern
    neg_e, neg_m = torch.ones(1, 3, 4), torch.ones(1, 3, dtype=torch.bool)
    paths = trainer._render_round([SampleSlot(object(), "cpu", None)], jobs, neg_e, neg_m,
                                  _Board(trainer.status, ""))
    assert [Path(p).name for p in paths] == names and all(Path(p).is_file() for p in paths)
    calls = trainer.arch.calls
    assert "context_latents" not in calls[0]  # the text-only prompt renders as before
    for call, it, k in zip(calls[1:], trainer.edit_pairs, (1, 0)):
        ref = call["context_latents"]
        assert isinstance(ref, list) and len(ref) == 1 and ref[0].shape == (1, 128, 2, 2)
        assert torch.equal(ref[0], torch.full((1, 128, 2, 2), float(k + 10)))
        assert torch.equal(call["pos"][0], torch.full((3, 4), float(k + 1)))  # the item's own cached features
        assert call["width"] == it.width and call["height"] == it.height
        assert call["steps"] == 5 and call["cfg"] == 3.0 and call["seed"] == 7


def test_edit_samples_render_without_sample_prompts(tmp_path):
    trainer = _edit_trainer(tmp_path)
    assert trainer._samples_on()
    assert [j.out_path.name for j in trainer._sample_jobs(250)] == ["edit_a_step000250_0.png",
                                                                    "edit_b_step000250_1.png"]


def test_fibo_arch_sample_takes_the_list_form(monkeypatch):
    seen = {}

    def fake_sample(*a, **kw):
        seen.update(kw)

    import rulztrainer.fibo.sampler as fs
    monkeypatch.setattr(fs, "sample", fake_sample)
    ref = torch.ones(1, 128, 2, 2)
    FiboArch().sample(None, None, None, None, None, context_latents=[ref])
    assert seen["context_latents"] is ref
    with pytest.raises(ValueError, match="exactly one"):
        FiboArch().sample(None, None, None, None, None, context_latents=[ref, ref])


def test_checkrun_edit_set_makes_matching_pairs(tmp_path):
    made = checkrun.make_edit_set(tmp_path / "set", pairs=6, held_out=2, side=64)
    assert made["pairs"] == 4 and made["held_out"] == 2
    train, held = checkrun.edit_pairs_in(made["train"]), checkrun.edit_pairs_in(made["heldout"])
    assert len(train) == 4 and len(held) == 2
    assert not {t.name for t, _, _ in train} & {t.name for t, _, _ in held}
    for target, control, caption in train + held:
        assert control.name == target.name and caption == checkrun.EDIT_CAPTION
        colour, grey = np.asarray(Image.open(target)), np.asarray(Image.open(control).convert("RGB"))
        assert colour.shape == grey.shape == (64, 64, 3)
        assert (grey[..., 0] == grey[..., 1]).all() and (grey[..., 1] == grey[..., 2]).all()
        assert not (colour[..., 0] == colour[..., 1]).all()  # the target has colour
        assert np.array_equal(grey[..., 0], np.asarray(Image.open(target).convert("L")))
    again = checkrun.make_edit_set(tmp_path / "again", pairs=6, held_out=2, side=64)  # fixed seed
    for (a, _, _), (b, _, _) in zip(checkrun.edit_pairs_in(made["train"]), checkrun.edit_pairs_in(again["train"])):
        assert a.read_bytes() == b.read_bytes()


def test_checkrun_edit_helpers():
    for n in (2, 3, 4, 7):
        order = checkrun.shuffled_order(n)
        assert sorted(order) == list(range(n)) and all(i != j for i, j in enumerate(order))
        assert order == checkrun.shuffled_order(n)
    assert checkrun.loss_fell([1.0] * 5 + [0.5] * 5)[0] is True
    assert checkrun.loss_fell([0.5] * 5 + [1.0] * 5)[0] is False
    assert checkrun.loss_fell([1.0, 0.5])[0] is None


def test_checkrun_edit_case_plans_on_fibo_and_not_on_the_fleet(tmp_path, monkeypatch):
    monkeypatch.setattr(checkrun, "MANIFESTS", tmp_path / "manifests")
    base = {"model_arch": "fibo2", "dataset_dir": str(tmp_path / "ds"), "output_dir": str(tmp_path / "out"),
            "steps": 2000, "region_weights": True, "sample_async": True}
    case = checkrun.case_named("fibo2_edit")
    manifest = checkrun.plan(base, [case], tag="e1", planner=lambda cfg, vram: 0)
    entry = manifest["cases"][0]
    assert entry["state"] == "queued", entry["reason"]
    cfg = TrainConfig.from_dict(entry["config"])
    assert cfg.has_edit_data() and cfg.dataset_specs()[0].control_dir == "control"
    assert entry["expect"]["edit_check"]["heldout"].endswith("heldout")
    assert not (tmp_path / "manifests").exists()  # nothing made by the plan (a dry run writes nothing)
    checkrun.prepare_files(manifest)
    assert len(checkrun.edit_pairs_in(cfg.dataset_specs()[0].path)) == checkrun.EDIT_PAIRS - checkrun.EDIT_HELD_OUT
    fleet = checkrun.plan(base, [case], tag="e2", fleet=True, planner=lambda cfg, vram: 0)
    assert fleet["cases"][0]["state"] == "skipped"
    krea = checkrun.plan(dict(base, model_arch="krea2"), [case], tag="e3", planner=lambda cfg, vram: 0)
    assert krea["cases"][0]["state"] == "skipped"


def test_checkrun_evaluates_the_edit_check(tmp_path):
    entry = {"name": "fibo2_edit", "job": "check_e_fibo2_edit", "state": "queued",
             "expect": {"steps": 10, "edit_check": {"heldout": "x"}}}
    folder = tmp_path / entry["job"]
    (folder / "samples").mkdir(parents=True)
    (folder / f"{entry['job']}.safetensors").write_bytes(b"x")
    (folder / "samples" / "edit_a_step000010_0.png").write_bytes(b"x")
    status = {"done": True, "stage": "finished", "step": 10, "total": 10, "loss": 0.3, "avg_loss": 0.4,
              "losses": [1.0] * 5 + [0.3] * 5}
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    res = checkrun.evaluate(entry, folder)
    assert res["verdict"] == "not exercised" and any("edit-check" in n for n in res["notes"])
    (folder / checkrun.EDIT_CHECK_FILE).write_text(json.dumps({"right": 0.2, "shuffled": 0.5, "render": "r.png"}),
                                                   encoding="utf-8")
    (folder / "r.png").write_bytes(b"x")
    assert checkrun.evaluate(entry, folder)["verdict"] == "pass"
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    (folder / checkrun.EDIT_CHECK_FILE).write_text(json.dumps({"right": 0.2, "shuffled": 0.5,
                                                              "render": str(outside)}), encoding="utf-8")
    escaped = checkrun.evaluate(entry, folder)
    assert escaped["verdict"] == "fail" and any("outside the job folder" in n for n in escaped["notes"])
    (folder / checkrun.EDIT_CHECK_FILE).write_text(json.dumps({"right": 0.6, "shuffled": 0.5, "render": "r.png"}),
                                                   encoding="utf-8")
    assert checkrun.evaluate(entry, folder)["verdict"] == "fail"


def test_the_blanket_edit_guard_is_gone():
    from rulztrainer import runplan

    source = inspect.getsource(Trainer._run)  # (its first checks are runplan.first_checks since release 2, stage 3b)
    assert "not yet available" not in source and "runplan.first_checks(cfg" in source
    assert "edit_run_settings(cfg)" in inspect.getsource(runplan.first_checks)
