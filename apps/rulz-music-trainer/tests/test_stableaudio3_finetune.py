"""Stable Audio 3 full fine-tune (M10): targets, frozen load, a short run, the LoRA exports and the offline export.

Tiny random models on the CPU, no downloads (the fixtures of test_stableaudio3.py).
"""
from __future__ import annotations

import json
import logging

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from rulzmusic.common import finetune as F
from rulzmusic.core.config import FinetuneConfig, LoopConfig
from rulzmusic.core.loop import DELTA_FILE, FineTuneRun, train
from rulzmusic.families.stableaudio3 import family as fam
from rulzmusic.families.stableaudio3 import finetune as sft
from rulzmusic.families.stableaudio3 import stage as st
from test_stableaudio3 import cached_item, make_stage, tiny_model, write_model_dir

FT = {"finetune": {"enabled": True}}
PI = ".parametrizations.weight.0."
LAYER = "model.transformer.layers.0.self_attn.to_qkv"  # names are relative to model.model (a DiTWrapper)


def loaded(tmp_path=None, **kw):
    stage, model, cfg = make_stage(tmp_path=tmp_path, **kw)
    nets = stage.load_trainable(FT)
    return stage, model, nets


def controller(stage, nets, windows_hint=2, anchor=0.0):
    roots, slots, identity = stage.finetune_targets(nets)
    ctl = F.FineTuneController(roots, slots, identity=identity, anchor=anchor)
    bpw = F.bytes_per_weight("adafactor", anchored=anchor > 0)
    total = ctl.n_params
    budget = (ctl.largest_layer_numel + total // windows_hint) * bpw
    ctl.plan(budget, bpw)
    return ctl


# ---- targets and frozen load

def test_targets_are_the_bare_dit_linears_and_skip_conv1d(caplog):
    stage, model, nets = loaded()
    with caplog.at_level(logging.INFO, logger="rulzmusic"):
        roots, slots, identity = stage.finetune_targets(nets)
    assert list(roots) == ["model"] and roots["model"] is model.model
    want = [n for n, m in model.model.named_modules() if type(m) is nn.Linear]
    assert [n for r, n in slots] == want and all(r == "model" for r, _ in slots)
    assert (("model", "model.preprocess_conv") not in slots) and (("model", "model.postprocess_conv") not in slots)
    assert any("2 Conv1d layer(s) skipped" in r.getMessage() for r in caplog.records)
    assert identity.family == "stableaudio3" and identity.variant == "small-music-base"
    assert stage.finetune_supported() is True


def test_include_patterns_and_the_conditioner_follow_the_lora_selection():
    stage, model, nets = loaded(targets=["self_attn", "layers.1.ff"])
    _, slots, _ = stage.finetune_targets(nets)
    names = [n for _, n in slots]
    assert names and all("self_attn" in n or "layers.1.ff" in n for n in names)
    assert any("layers.1.ff" in n for n in names) and not any("cross_attn" in n for n in names)
    # include_conditioner: root "conditioner" with names relative to model.conditioner
    stage, model, nets = loaded(include_conditioner=True)
    roots, slots, _ = stage.finetune_targets(nets)
    assert set(roots) == {"model", "conditioner"} and roots["conditioner"] is model.conditioner
    cond = [n for r, n in slots if r == "conditioner"]
    assert cond == ["conditioners.seconds_total.embedder.embedding.1"]
    # the default leaves it out
    stage, _, nets = loaded()
    assert all(r == "model" for r, _ in stage.finetune_targets(nets)[1])
    with pytest.raises(F.FineTuneError):
        stage, _, nets = loaded(targets=["no_such_layer"])
        stage.finetune_targets(nets)


def test_fine_tune_mode_loads_frozen_without_parametrizations():
    stage, model, nets = loaded()
    assert nets == {"dit": model} and stage.lora_layers == []
    assert not any(hasattr(m, "parametrizations") for m in model.modules())
    assert not any(p.requires_grad for p in model.parameters())
    assert not any("lora_" in k or "magnitude" in k for k in model.state_dict())
    # the same stage without the flag still adds the adapter
    stage2, model2, _ = make_stage()
    stage2.load_trainable({})
    assert any(hasattr(m, "parametrizations") for m in model2.modules())


def test_reserve_is_a_positive_estimate_that_grows_with_the_crop():
    short, _, _ = make_stage(max_seconds=4.0)
    long, _, _ = make_stage(max_seconds=40.0)
    assert 0 < short.finetune_reserve_bytes(None) < long.finetune_reserve_bytes(None)
    medium, _, _ = make_stage(medium=True)
    assert medium.finetune_reserve_bytes({}) > 0


def test_identity_fingerprint_covers_checkpoint_variant_and_precision(tmp_path):
    model, cfg = tiny_model()
    licence = tmp_path / "LICENSE.md"
    licence.write_text("licence\n", encoding="utf-8")
    folder = write_model_dir(tmp_path / "m", model, cfg, licence)
    files = fam.files_in(folder, "small-music-base")

    def ident(dtype="float32", variant="small-music-base", ckpt=None):
        s = st.StableAudio3Stage(st.SA3Settings(variant=variant, model_dtype=dtype, device="cpu"),
                                 files if ckpt is None else ckpt, model_factory=lambda: model, model_config=cfg)
        s.load_trainable(FT)
        return s.finetune_targets({"dit": model})[2]

    a = ident()
    assert a.base_fingerprint.startswith("sha256:") and ident() == a
    assert ident(dtype="bfloat16").base_fingerprint != a.base_fingerprint
    assert ident(variant="small-sfx-base").base_fingerprint != a.base_fingerprint
    other, other_cfg = tiny_model(seed=3)
    files2 = fam.files_in(write_model_dir(tmp_path / "m2", other, other_cfg, licence), "small-music-base")
    files2 = type(files)(**{**files2.__dict__})
    # a different checkpoint header (other tensor set) gives another fingerprint
    from safetensors.torch import save_file
    state = {k: v.contiguous() for k, v in other.state_dict().items() if "parametrizations" not in k}
    state["extra.weight"] = torch.zeros(3)
    save_file(state, str(files2.ckpt_path))
    assert ident(ckpt=files2).base_fingerprint != a.base_fingerprint


# ---- a short run, and the exports

def run_short(tmp_path, steps=4, **kw):
    stage, model, nets = loaded(tmp_path=tmp_path, **kw)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    ctl = controller(stage, nets, windows_hint=2)
    assert len(ctl.windows) >= 2
    run = FineTuneRun(ctl, window_steps=2, optimizer=FinetuneConfig().optimizer_settings())
    items = [cached_item(frames=30, seed=1), cached_item(frames=60, seed=2)]
    cfg = LoopConfig(steps=steps, lr=1e-3, timestep_mode="reference", seed=0, output_dir=str(tmp_path / "run"),
                     save_every=0)
    result = train(stage, items, cfg, nets=nets, finetune=run)
    return stage, model, nets, ctl, base, result


def test_a_bf16_model_trains_in_fine_tune_mode(tmp_path):
    # Live test 2026-12-02 (RTX 5090): the bf16 Small model failed its first step, a float32 input meeting the
    # bf16 Conv1d that a fine-tune leaves alone (a LoRA's parametrizations hand it float32 weights).
    import dataclasses

    stage, model, nets = loaded(tmp_path=tmp_path)
    model.to(torch.bfloat16)  # what a bf16 load gives (the tiny fixture builds float32)
    stage.trained_settings = dataclasses.replace(stage.trained_settings, model_dtype="bfloat16")
    ctl = controller(stage, nets, windows_hint=1)
    run = FineTuneRun(ctl, window_steps=25, optimizer=FinetuneConfig().optimizer_settings())
    items = [cached_item(frames=30, seed=1)]
    cfg = LoopConfig(steps=2, lr=1e-3, timestep_mode="reference", seed=0, output_dir=str(tmp_path / "run"),
                     save_every=0)
    result = train(stage, items, cfg, nets=nets, finetune=run)
    assert result.step == 2 and all(torch.isfinite(torch.tensor(result.losses)))
    assert model.model.model.preprocess_conv.weight.dtype == torch.bfloat16  # the Conv1d stays frozen in bf16


def test_a_short_fine_tune_trains_two_windows_and_extracts(tmp_path):
    stage, model, nets, ctl, base, result = run_short(tmp_path, steps=4)
    assert result.step == 4 and all(torch.isfinite(torch.tensor(result.losses)))
    assert ctl.rotations >= 1
    delta_path = tmp_path / "run" / DELTA_FILE
    assert delta_path.is_file()
    state = model.state_dict()
    moved = [k for k in state if not torch.equal(state[k], base[k])]
    assert moved and all(k.endswith(".weight") for k in moved)
    assert not any("preprocess_conv" in k or "postprocess_conv" in k for k in moved)  # Conv1d untouched
    _, factors = F.extract_delta_file(delta_path, [4])
    assert factors[4]
    paths = stage.finetune_export(factors, tmp_path / "out", "song", step=4, final=True, partial=result.finetune_saves[-1].partial,
                                  meta={"trainer": "x", "steps": 4})
    assert {p.name for p in paths} == {"song-ft-r4.safetensors", "song-ft-r4_sa3.safetensors",
                                       "song-ft-r4.NOTICE.txt", "song-ft-r4.LICENSE.md"}
    with safe_open(str(tmp_path / "out" / "song-ft-r4_sa3.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert json.loads(meta["lora_config"])["adapter_type"] == "lora" and meta["rulzmusic_finetune"] == "true"
    assert meta["rulzmusic_steps"] == "4" and meta["license"] == fam.LICENSE_NAME


def test_export_key_names_are_those_of_the_lora_export(tmp_path):
    ref, _, _ = make_stage(tmp_path=tmp_path)
    ref.load_trainable({})
    with torch.no_grad():
        for _, p in ref.lora_layers:
            p.lora_B.normal_(0, 0.1)
    lora = ref.export_run(tmp_path / "ref", "ref", {})
    comfy_ref = set(load_file(str(lora["lora"])))
    official_ref = set(load_file(str(lora["sa3_lora"])))

    stage, model, nets = loaded(tmp_path=tmp_path)
    ctl = controller(stage, nets, windows_hint=1)
    ctl.activate(0)
    live = model.model.get_submodule(LAYER)
    with torch.no_grad():
        live.weight.add_(torch.randn_like(live.weight) * 0.01)
    factors = ctl.extract([8])
    ctl.deactivate()
    assert ("model", LAYER) in factors[8]
    paths = stage.finetune_export(factors, tmp_path / "out", "k", step=2, final=False, partial=False, meta={})
    comfy = load_file(str(tmp_path / "out" / "k-ft-step000002-r8.safetensors"))
    official = load_file(str(tmp_path / "out" / "k-ft-step000002-r8_sa3.safetensors"))
    assert len(paths) == 4
    stem = "diffusion_model." + LAYER[len("model."):]
    assert set(comfy) == {f"{stem}.lora_A.weight", f"{stem}.lora_B.weight", f"{stem}.alpha"}
    assert set(comfy) <= comfy_ref
    assert set(official) == {f"{LAYER}{PI}lora_A", f"{LAYER}{PI}lora_B"} and set(official) <= official_ref
    assert comfy[f"{stem}.lora_A.weight"].dtype == torch.float16 and float(comfy[f"{stem}.alpha"]) == 8.0
    assert official[f"{LAYER}{PI}lora_A"].dtype == torch.float16


def _delta_of(path, module, official):
    """B @ A of one layer from the written file: the update (before the scale)."""
    state = load_file(str(path))
    if official:
        return state[f"{module}{PI}lora_B"].float() @ state[f"{module}{PI}lora_A"].float(), \
            state[f"{module}{PI}lora_A"].shape[0]
    return state[f"diffusion_model.{module[6:]}.lora_B.weight"].float() @ \
        state[f"diffusion_model.{module[6:]}.lora_A.weight"].float(), \
        float(state[f"diffusion_model.{module[6:]}.alpha"]), \
        state[f"diffusion_model.{module[6:]}.lora_A.weight"].shape[0]


def test_both_files_load_to_the_extracted_update_with_a_capped_rank_layer(tmp_path):
    stage, model, nets = loaded(tmp_path=tmp_path)
    ctl = controller(stage, nets, windows_hint=1)
    ctl.activate(0)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for slot in ctl.slots.values():
            lin = model.model.get_submodule(slot.name)
            lin.weight.add_(torch.randn(lin.weight.shape, generator=g) * 0.02)
    factors = ctl.extract([8, 40])
    ctl.deactivate()
    capped = [n for (r, n), f in factors[40].items() if f.rank < 40]
    assert "model.transformer.project_out" in capped  # [16, 128]: rank capped at 16
    stage.finetune_export(factors, tmp_path / "out", "cap", step=9, final=True, partial=False, meta={})
    out = tmp_path / "out"
    for rank in (8, 40):
        comfy_path, official_path = out / f"cap-ft-r{rank}.safetensors", out / f"cap-ft-r{rank}_sa3.safetensors"
        with safe_open(str(official_path), framework="pt") as f:
            config = json.loads(f.metadata()["lora_config"])
        top = max(f.rank for f in factors[rank].values())
        assert config["rank"] == top and config["alpha"] == float(top)
        for (root, name), f in factors[rank].items():
            want = f.up @ f.down
            scale_norm = float(want.norm()) + 1e-12
            bc, alpha, k = _delta_of(comfy_path, name, False)
            assert k == top and alpha == float(top)  # padded to the file's rank, alpha = rank: scale 1
            assert float((bc * alpha / k - want).norm()) / scale_norm < 2e-3, name
            bo, ko = _delta_of(official_path, name, True)
            assert ko == top  # one rank for the file, zero-padded
            assert float((bo * config["alpha"] / config["rank"] - want).norm()) / scale_norm < 2e-3, name
    # the official loader (vendored) turns the official file into W0 + the same update
    from rulzmusic.families.stableaudio3.vendor.models.lora import load_and_apply_loras

    fresh, _ = tiny_model()
    ref = {k: v.clone() for k, v in fresh.model.state_dict().items()}
    load_and_apply_loras(fresh, [str(out / "cap-ft-r40_sa3.safetensors")], "diffusion_cond_inpaint")
    for name in ("model.transformer.project_out", LAYER):
        layer = fresh.model.get_submodule(name)
        f = factors[40][("model", name)]
        got = layer.weight - ref[f"{name}.weight"]
        assert float((got - f.up @ f.down).norm()) / float((f.up @ f.down).norm()) < 2e-3, name


def test_the_conditioner_is_warned_about_and_left_out_of_the_comfyui_file(tmp_path, caplog):
    stage, model, nets = loaded(tmp_path=tmp_path, include_conditioner=True)
    ctl = controller(stage, nets, windows_hint=1)
    ctl.activate(0)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for slot in ctl.slots.values():
            lin = ctl.roots[slot.root].get_submodule(slot.name)
            lin.weight.add_(torch.randn(lin.weight.shape, generator=g) * 0.02)
    factors = ctl.extract([4])
    ctl.deactivate()
    assert ("conditioner", "conditioners.seconds_total.embedder.embedding.1") in factors[4]
    with caplog.at_level(logging.WARNING, logger="rulzmusic"):
        stage.finetune_export(factors, tmp_path / "out", "c", step=3, final=True, partial=False, meta={})
    assert any("conditioner" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
    comfy = load_file(str(tmp_path / "out" / "c-ft-r4.safetensors"))
    official = load_file(str(tmp_path / "out" / "c-ft-r4_sa3.safetensors"))
    assert not any("seconds_total" in k for k in comfy)
    cond_key = "conditioners.seconds_total.embedder.embedding.1" + PI + "lora_A"
    assert cond_key in official
    with safe_open(str(tmp_path / "out" / "c-ft-r4_sa3.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert meta["rulzmusic_finetune_conditioner_in_comfyui_file"] == "false"
    assert meta["rulzmusic_finetune_conditioner_layers"] == "1"
    assert json.loads(meta["lora_config"])["exclude"] is None  # the official loader adapts the conditioner too


def test_export_is_offline_from_a_delta_file(tmp_path):
    stage, model, nets, ctl, base, result = run_short(tmp_path, steps=3)
    delta_path = tmp_path / "run" / DELTA_FILE
    # a stage built from the settings alone: no model, no encoders, no loaded weights
    licence = tmp_path / "LICENSE.md"
    licence.write_text("licence\n", encoding="utf-8")
    offline = st.StableAudio3Stage(st.SA3Settings(model_dtype="float32", device="cpu", max_seconds=8.0),
                                   license_path=licence)
    df, factors = F.extract_delta_file(delta_path, [2, 6])
    assert df.identity.family == "stableaudio3"
    paths = offline.finetune_export(factors, tmp_path / "offline", "o", step=3, final=True, partial=False,
                                    meta={"steps": 3})
    assert offline.model is None
    assert sorted(p.name for p in paths if p.suffix == ".safetensors") == [
        "o-ft-r2.safetensors", "o-ft-r2_sa3.safetensors", "o-ft-r6.safetensors", "o-ft-r6_sa3.safetensors"]
    assert (tmp_path / "offline" / "o-ft-r2.LICENSE.md").read_bytes() == licence.read_bytes()
    stage.finetune_export(factors, tmp_path / "online", "o", step=3, final=True, partial=False, meta={"steps": 3})
    a = load_file(str(tmp_path / "offline" / "o-ft-r6.safetensors"))
    b = load_file(str(tmp_path / "online" / "o-ft-r6.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _extract_offline(tmp_path, monkeypatch, with_license_text):
    from safetensors.torch import save_file

    from rulzmusic import extract_finetune

    stage, model, nets, ctl, base, result = run_short(tmp_path, steps=4)
    delta = tmp_path / "run" / DELTA_FILE
    if with_license_text:  # what train.py stores at training time (stage.finetune_license_text())
        text = stage.finetune_license_text()
        assert text
        with safe_open(str(delta), framework="pt") as f:
            meta, tensors = dict(f.metadata()), {k: f.get_tensor(k) for k in f.keys()}
        save_file(tensors, str(delta), metadata={**meta, "license_text": text})

    def boom(*a, **k):
        raise AssertionError("a model file was resolved")

    monkeypatch.setattr(fam.StableAudio3Family, "resolve", boom)
    monkeypatch.setattr(fam.StableAudio3Family, "configure", boom)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    return stage, delta, extract_finetune


def test_offline_extraction_resolves_nothing_and_keeps_licence_and_notice(tmp_path, monkeypatch):
    stage, delta, extract_finetune = _extract_offline(tmp_path, monkeypatch, True)
    paths = extract_finetune.extract(delta, [4], tmp_path / "x", name="song")
    assert {p.name for p in paths} == {"song-ft-r4.safetensors", "song-ft-r4_sa3.safetensors",
                                       "song-ft-r4.NOTICE.txt", "song-ft-r4.LICENSE.md"}
    licence = (tmp_path / "x" / "song-ft-r4.LICENSE.md").read_text(encoding="utf-8")
    assert licence == stage.finetune_license_text() and (tmp_path / "x" / "song-ft-r4.NOTICE.txt").read_text()
    with safe_open(str(tmp_path / "x" / "song-ft-r4_sa3.safetensors"), framework="pt") as f:
        assert f.metadata()["license"] == fam.LICENSE_NAME


def test_offline_extraction_without_a_stored_licence_is_refused_not_downloaded(tmp_path, monkeypatch):
    _, delta, extract_finetune = _extract_offline(tmp_path, monkeypatch, False)
    with pytest.raises(F.FineTuneError, match="License text is not available"):
        extract_finetune.extract(delta, [4], tmp_path / "x")
    assert not list((tmp_path / "x").glob("*.safetensors"))
