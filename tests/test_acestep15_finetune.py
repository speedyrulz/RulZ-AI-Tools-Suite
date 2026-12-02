"""ACE-Step 1.5 on the shared fine-tune interface (M10): targets (bf16 and int8), no adapters, a short fine-tune through
core.loop.train on CPU with two forced windows, the LoRA export (same keys as a trained LoRA), the effective update of the
exported factors, and the export from a delta file alone."""
import copy
import json
import warnings
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from rulzmusic.common import finetune as F
from rulzmusic.common.lora import LoRALinear, inject_lora
from rulzmusic.common.quant import QuantLinear
from rulzmusic.core.config import LoopConfig
from rulzmusic.core.loop import DELTA_FILE, FineTuneRun, train
from rulzmusic.families.acestep15 import export as ace_export
from rulzmusic.families.acestep15 import finetune as ace_ft
from rulzmusic.families.acestep15 import quantize as ace_quant
from rulzmusic.families.acestep15.export import ACE_PREFIX
from rulzmusic.families.acestep15.stage import AceStepAcousticStage, AceStepFiles, AceStepSettings

from test_acestep15_stage import cached_item, tiny_model, tiny_stage

warnings.filterwarnings("ignore")

FT = {"finetune": {"enabled": True}}
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")


@pytest.fixture()
def small_int8(monkeypatch):
    """The tiny decoder is far below the 1024-wide layers the int8 path quantizes: lower the width limit for the test."""
    monkeypatch.setattr(ace_quant, "QUANT_MIN_DIM", 8)


def ft_stage(seed: int = 7, dtype: str = "float32", **settings):
    stage = tiny_stage(seed=seed, dtype=dtype, **settings)
    nets = stage.load_trainable(FT)
    return stage, nets


def expected_names(seed: int = 7, targets=ATTN) -> list[str]:
    """What inject_lora wraps on a fresh copy of the same model."""
    inj = inject_lora(tiny_model(seed).decoder, 4, 8.0, targets)
    return list(inj)


def planned(stage, nets, windows: int = 2, anchor: float = 0.01):
    roots, slots, ident = stage.finetune_targets(nets)
    ctl = F.FineTuneController(roots, slots, identity=ident, anchor=anchor, device="cpu")
    total = ctl.n_params * F.bytes_per_weight("adafactor")
    ctl.plan(total // windows + 1, F.bytes_per_weight("adafactor"))
    assert len(ctl.windows) == windows
    return ctl


# ---------------------------------------------------------------- targets, identity, no adapters
def test_targets_bf16_match_inject_lora_names():
    stage, nets = ft_stage(dtype="bfloat16")
    roots, slots, ident = stage.finetune_targets(nets)
    assert list(roots) == ["decoder"] and roots["decoder"] is nets["dit"].decoder
    assert [n for _, n in slots] == expected_names() and all(r == "decoder" for r, _ in slots)
    assert all(type(roots["decoder"].get_submodule(n)) is nn.Linear for _, n in slots)
    assert (ident.family, ident.variant) == ("acestep15", "base")
    assert ident.base_fingerprint.startswith("bf16/bfloat16:")
    assert stage.finetune_supported()


def test_explicit_targets_and_empty_targets():
    stage, nets = ft_stage(targets=("down_proj", "q_proj"))
    names = [n for _, n in stage.finetune_targets(nets)[1]]
    assert names == expected_names(targets=("down_proj", "q_proj"))
    assert any(n.endswith("down_proj") for n in names) and any(n.endswith("q_proj") for n in names)
    stage, nets = ft_stage(targets=("no_such_layer",))
    with pytest.raises(F.FineTuneError, match="no decoder layer matches"):
        stage.finetune_targets(nets)


def test_targets_int8_keep_quantlinear(small_int8):
    stage, nets = ft_stage(base_precision="int8")
    roots, slots, ident = stage.finetune_targets(nets)
    mods = [roots["decoder"].get_submodule(n) for _, n in slots]
    assert [n for _, n in slots] == expected_names()
    assert mods and all(isinstance(m, QuantLinear) for m in mods)  # after quantization, preserved as QuantLinear
    assert ident.base_fingerprint.startswith("int8/float32:")
    ctl = F.FineTuneController(roots, slots, identity=ident, device="cpu")  # the controller accepts them
    assert {s.fmt for s in ctl.slots.values()} == {"int8"}


def test_fingerprint_covers_weights_and_precision(small_int8):
    base = ft_stage(seed=7)[0].finetune_targets(ft_stage(seed=7)[1])[2].base_fingerprint
    again = ft_stage(seed=7)
    assert again[0].finetune_targets(again[1])[2].base_fingerprint == base  # same weights, same identity
    other = ft_stage(seed=8)
    assert other[0].finetune_targets(other[1])[2].base_fingerprint != base  # other weights
    q = ft_stage(seed=7, base_precision="int8")
    qfp = q[0].finetune_targets(q[1])[2].base_fingerprint
    assert qfp != base and qfp.startswith("int8/")  # same checkpoint, other precision


def test_fingerprint_from_weight_files(tmp_path):
    dit = tmp_path / "dit"
    dit.mkdir()
    w = {"a": torch.arange(64, dtype=torch.float32)}
    save_file(w, str(dit / "model.safetensors"))
    fp = ace_ft.weights_fingerprint([dit / "model.safetensors"])
    import os
    os.utime(dit / "model.safetensors", (1, 1))  # a copy keeps the identity: no modification time in it
    assert ace_ft.weights_fingerprint([dit / "model.safetensors"]) == fp
    save_file({"a": torch.arange(64, dtype=torch.float32) + 1}, str(dit / "model.safetensors"))
    assert ace_ft.weights_fingerprint([dit / "model.safetensors"]) != fp  # content
    save_file({"b": torch.arange(64, dtype=torch.float32)}, str(dit / "model.safetensors"))
    assert ace_ft.weights_fingerprint([dit / "model.safetensors"]) != fp  # header
    files = AceStepFiles("base", dit, tmp_path, tmp_path, tmp_path / "s.pt")
    stage = AceStepAcousticStage(AceStepSettings(model_dtype="float32", device="cpu", max_seconds=0.6),
                                 files, model_factory=lambda: tiny_model(7))
    nets = stage.load_trainable(FT)
    ident = stage.finetune_targets(nets)[2]
    assert ident.base_fingerprint == "bf16/float32:" + ace_ft.weights_fingerprint([dit / "model.safetensors"])


def test_fine_tune_mode_injects_no_adapter_and_freezes_everything(small_int8):
    for kwargs in ({}, {"base_precision": "int8"}):
        stage, nets = ft_stage(**kwargs)
        model = nets["dit"]
        assert stage.injected == {}
        assert not any(isinstance(m, LoRALinear) for m in model.modules())
        assert not any(p.requires_grad for p in model.parameters())
        assert any(isinstance(m, QuantLinear) for m in model.modules()) == (kwargs != {})
    # the ordinary path is unchanged, and a model with adapters is refused by finetune_targets
    normal = tiny_stage(seed=7)
    nets = normal.load_trainable(None)
    assert normal.injected and any(isinstance(m, LoRALinear) for m in nets["dit"].modules())
    with pytest.raises(F.FineTuneError, match="adapters injected"):
        normal.finetune_targets(nets)
    off = tiny_stage(seed=7)
    off.load_trainable({"finetune": {"enabled": False}})
    assert off.injected
    for cfg in (None, {}, LoopConfig(), {"finetune": None}):
        assert not ace_ft.is_enabled(cfg)
    assert ace_ft.is_enabled(FT) and ace_ft.is_enabled(type("C", (), {"finetune": type("E", (), {"enabled": True})})())


def test_find_slots_refuses_an_injected_adapter():
    model = tiny_model(7)
    inject_lora(model.decoder, 4, 8.0, ATTN)
    with pytest.raises(F.FineTuneError, match="not a bare Linear"):
        ace_ft.find_slots(model.decoder, ATTN)


# ---------------------------------------------------------------- reserve
def test_reserve_is_a_positive_estimate_that_follows_the_settings():
    stage = tiny_stage()
    base = stage.finetune_reserve_bytes(LoopConfig())
    assert isinstance(base, int) and base > 0
    assert base > ace_ft.RENDER_BYTES  # the renders alone are part of it
    long = tiny_stage(max_seconds=30.0)
    short = tiny_stage(max_seconds=2.0)
    assert long.finetune_reserve_bytes(LoopConfig()) > short.finetune_reserve_bytes(LoopConfig()) > 0
    assert long.finetune_reserve_bytes({"batch_size": 4}) > long.finetune_reserve_bytes({"batch_size": 1})
    assert (long.finetune_reserve_bytes({"gradient_checkpointing": True})
            < long.finetune_reserve_bytes({"gradient_checkpointing": False}))
    xl = tiny_stage(variant="xl-base", max_seconds=30.0)  # dims from the loaded model's config once loaded
    assert xl.finetune_reserve_bytes() > 0
    stage.load_trainable(FT)
    assert stage.finetune_reserve_bytes(LoopConfig()) > 0  # from the tiny model's own config


# ---------------------------------------------------------------- a fine-tune through the loop, and its export
def run_fine_tune(tmp_path, small=None, **settings):
    stage, nets = ft_stage(**settings)
    ctl = planned(stage, nets, windows=2)
    saves = []
    cfg = LoopConfig(steps=8, lr=3e-3, batch_size=1, grad_accum=1, seed=3, max_grad_norm=1.0,
                     output_dir=str(tmp_path / "run"))
    items = [cached_item(12, seed=1), cached_item(20, seed=2)]
    result = train(stage, items, cfg, nets=nets, finetune=FineTuneRun(ctl, window_steps=2, on_save=saves.append))
    return stage, nets, ctl, result, saves


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_short_fine_tune_two_windows_then_export(tmp_path, small_int8, precision):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path, base_precision=precision)
    assert result.step == 8 and torch.isfinite(torch.tensor(result.losses)).all()
    assert len(ctl.windows) == 2 and ctl.rotations >= 1
    assert saves and saves[-1].final and not saves[-1].partial
    assert (tmp_path / "run" / DELTA_FILE).is_file()
    assert not any(isinstance(m, LoRALinear) for m in nets["dit"].modules())
    factors = ctl.extract([4, 64])
    moved = {k for k, f in factors[4].items()}
    assert moved == {F.split_key(k) for w in ctl.windows for k in w}  # every layer of both windows moved
    out = tmp_path / "out"
    paths = stage.finetune_export(factors, out, "song", step=8, final=True, partial=False, meta={"note": "x"})
    names = sorted(p.name for p in paths)
    assert names == ["song-ft-r4.safetensors", "song-ft-r4_peft", "song-ft-r64.safetensors", "song-ft-r64_peft"]
    assert all(p.exists() for p in paths)
    meta = ace_export_meta(out / "song-ft-r4.safetensors")
    assert meta["rulzmusic_finetune_step"] == "8" and meta["rulzmusic_finetune_partial"] == "false"
    assert meta["rulzmusic_finetune_final"] == "true" and meta["rulzmusic_note"] == "x"
    assert meta["rulzmusic_variant"] == "base" and meta["rulzmusic_alpha_folded"]
    assert meta["rulzmusic_rank"] == "4" and meta["rulzmusic_alpha"] == "4.0"


def ace_export_meta(path: Path) -> dict:
    with safe_open(str(path), "pt") as f:
        return dict(f.metadata())


def test_export_keys_match_a_normal_lora_export(tmp_path):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    ft_paths = stage.finetune_export(ctl.extract([4]), tmp_path / "out", "ft", step=6, final=True, partial=False,
                                     meta={})
    ft_state = load_file(str(ft_paths[0]))
    normal = tiny_stage(seed=7)  # the same fixture, an ordinary rank-4 LoRA
    normal.load_trainable(None)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for m in normal.injected.values():
            m.lora_up.weight.copy_(torch.randn(m.lora_up.weight.shape, generator=g) * 0.05)
    lora_state = normal.export(fmt="ace_peft")
    assert set(ft_state) == set(lora_state)
    assert all(k.startswith(ACE_PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")) for k in ft_state)
    for k, v in lora_state.items():
        assert ft_state[k].shape == v.shape and ft_state[k].dtype == v.dtype, k
    # the same metadata keys a trained LoRA file has (plus the fine-tune's own)
    lora_file = tmp_path / "lora.safetensors"
    normal.export(fmt="ace_peft", path=lora_file)
    assert set(ace_export_meta(lora_file)) <= set(ace_export_meta(ft_paths[0]))
    # and the same folder layout
    folder = ft_paths[1]
    assert sorted(p.name for p in folder.iterdir()) == ["adapter_config.json", "adapter_model.safetensors",
                                                        "rulzmusic_adapter.json"]
    assert set(load_file(str(folder / "adapter_model.safetensors"))) == set(ft_state)
    cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA" and cfg["r"] == 4 and cfg["lora_alpha"] == 4.0 and "rank_pattern" not in cfg
    assert cfg["target_modules"] == sorted(ATTN)


def test_exported_factors_equal_the_controllers_extraction(tmp_path):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    ctl.deactivate() if ctl.active is not None else None
    factors = ctl.extract([64])  # 64 > min(out, in): every layer is capped to its full rank
    paths = stage.finetune_export(factors, tmp_path / "out", "x", step=6, final=True, partial=False, meta={})
    state = load_file(str(paths[0]))
    assert factors[64]
    for (root, name), fac in factors[64].items():
        a = state[f"{ACE_PREFIX}{name}.lora_A.weight"]
        b = state[f"{ACE_PREFIX}{name}.lora_B.weight"]
        assert a.shape == (fac.rank, ctl.slots[F.slot_key(root, name)].shape[1])
        assert b.shape == (ctl.slots[F.slot_key(root, name)].shape[0], fac.rank)
        assert fac.alpha == float(fac.rank)  # scale folded: alpha / rank = 1, the file holds no alpha key
        assert torch.allclose(b @ a, fac.up @ fac.down, atol=1e-6)
        slot = ctl.slots[F.slot_key(root, name)]
        assert torch.allclose(b @ a, ctl.delta_of(slot), atol=2e-4 + 2e-2 * float(ctl.delta_of(slot).abs().max()))
    assert not any(k.endswith(".alpha") for k in state)


def test_rank_cap_per_layer_in_file_and_peft_config(tmp_path):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    factors = ctl.extract([64])
    paths = stage.finetune_export(factors, tmp_path / "out", "cap", step=6, final=True, partial=False, meta={})
    ranks = {n: f.rank for (_, n), f in factors[64].items()}
    assert set(ranks.values()) == {16, 32}  # k / v are [16, 32], q / o [32, 32]: capped, not all equal
    meta = ace_export_meta(paths[0])
    assert meta["rulzmusic_rank"] == "32"
    assert json.loads(meta["rulzmusic_rank_by_module"]) == ranks
    assert json.loads(meta["rulzmusic_alpha_by_module"]) == {n: float(r) for n, r in ranks.items()}
    cfg = json.loads((paths[1] / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 32 and cfg["lora_alpha"] == 32.0
    assert cfg["rank_pattern"] == {n: r for n, r in ranks.items() if r != 32} and cfg["rank_pattern"]
    assert cfg["alpha_pattern"] == {n: float(r) for n, r in cfg["rank_pattern"].items()}
    state = load_file(str(paths[0]))
    for n, r in ranks.items():
        assert state[f"{ACE_PREFIX}{n}.lora_A.weight"].shape[0] == r


def test_non_final_save_name_and_partial_flag(tmp_path):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    paths = stage.finetune_export(ctl.extract([8]), tmp_path / "o", "n", step=10, final=False, partial=True, meta={})
    assert sorted(p.name for p in paths) == ["n-ft-step000010-r8.safetensors", "n-ft-step000010-r8_peft"]
    meta = ace_export_meta(paths[0])
    assert meta["rulzmusic_finetune_final"] == "false" and meta["rulzmusic_finetune_partial"] == "true"
    with pytest.raises(ValueError, match="root"):
        bad = {r: {("other", n): f for (_, n), f in fs.items()} for r, fs in ctl.extract([8]).items()}
        stage.finetune_export(bad, tmp_path / "b", "n", step=1, final=True, partial=False, meta={})
    with pytest.raises(ValueError, match="no layer"):
        stage.finetune_export({8: {}}, tmp_path / "e", "n", step=1, final=True, partial=False, meta={})


def test_offline_export_from_a_delta_file_needs_no_model(tmp_path):
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    delta = tmp_path / "run" / DELTA_FILE
    live = stage.finetune_export(ctl.extract([4]), tmp_path / "live", "m", step=6, final=True, partial=False, meta={})
    # a stage built from the config alone: no model, no files, no factory
    offline = AceStepAcousticStage(AceStepSettings(variant="base", model_dtype="float32", device="cpu"))
    assert offline.model is None
    df, factors = F.extract_delta_file(delta, [4])
    assert df.identity.family == "acestep15" and df.identity.variant == "base"
    paths = offline.finetune_export(factors, tmp_path / "off", "m", step=int(df.metadata["step"]),
                                    final=True, partial=False, meta={})
    assert offline.model is None
    assert [p.name for p in paths] == [p.name for p in live]
    a, b = load_file(str(paths[0])), load_file(str(live[0]))
    assert set(a) == set(b)
    for k in a:  # the delta file holds bf16 deltas: equal up to that rounding of the update
        if k.endswith("lora_A.weight"):
            name = k[len(ACE_PREFIX):-len(".lora_A.weight")]
            ua, ub = a[ACE_PREFIX + name + ".lora_B.weight"] @ a[k], b[ACE_PREFIX + name + ".lora_B.weight"] @ b[k]
            assert torch.allclose(ua, ub, atol=1e-4 + 2e-2 * float(ub.abs().max())), name
    # the delta file's targets are the decoder layers the live run reported, relative to the decoder
    assert all(root == "decoder" and name.startswith("layers.") for root, name in df.deltas)
    xl = AceStepAcousticStage(AceStepSettings(variant="xl-base"))
    assert load_file(str(xl.finetune_export(factors, tmp_path / "xl", "m", step=1, final=True, partial=False,
                                            meta={})[0]))
    assert ace_export_meta(tmp_path / "xl" / "m-ft-r4.safetensors")["rulzmusic_variant"] == "xl-base"


def test_the_fine_tune_changes_the_model_only_in_the_selected_layers(tmp_path):
    base = tiny_model(7)
    stage, nets, ctl, result, saves = run_fine_tune(tmp_path)
    selected = {n for _, n in ctl.slot_ids()}
    after = nets["dit"].state_dict()
    for k, v in base.state_dict().items():
        name = k[len("decoder."):-len(".weight")] if k.startswith("decoder.") and k.endswith(".weight") else None
        if name in selected:
            assert not torch.equal(after[k], v), k
        else:
            assert torch.equal(after[k], v), k


def test_extract_cli_builds_the_stage_without_resolving_any_model_file(tmp_path, monkeypatch, capsys):
    from rulzmusic import extract_finetune
    from rulzmusic.families.acestep15.family import AceStep15Family

    run_fine_tune(tmp_path)
    delta = tmp_path / "run" / DELTA_FILE

    def boom(*a, **k):
        raise AssertionError("a model file was resolved")

    monkeypatch.setattr(AceStep15Family, "resolve", boom)
    monkeypatch.setattr(AceStep15Family, "configure", boom)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert extract_finetune.main([str(delta), "--rank", "4", "--out", str(tmp_path / "x")]) == 0
    printed = capsys.readouterr().out.split()
    assert any(p.endswith("-ft-r4.safetensors") and Path(p).is_file() for p in printed)
    assert any(p.endswith("-ft-r4_peft") and Path(p).is_dir() for p in printed)
