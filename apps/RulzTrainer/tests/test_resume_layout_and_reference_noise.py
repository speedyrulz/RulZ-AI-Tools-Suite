"""4.46.0 fixes found by reading AkaneTendo25's musubi-tuner fork (branch minimax-h3) beside this trainer:

- a resumed run keeps the blocks of the LoRA it continues: a stills-only MiniMax H3 run trains blocks 20-49 by itself,
  which config.yaml (what the out-of-memory restart reads) does not hold, so its training state refused to load and a
  resume_from trained fresh layers in blocks 0-19; resume_from refuses a file that matches no layer and names partial
  ones (the fork's 360117b);
- a LoRA-off reference pass sees the silent-audio rows of the LoRA-on pass it is compared with (DOP, the region prior,
  the training maps; the fork replays the student's RNG the same way, 138a92d);
- the value rows of H3's fused attention projection are copied before attention once their view spans more than the
  int32 range (the fork's af74039, kohya-ss/musubi-tuner#1089)."""
import json
import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rulztrainer import lora as lora_mod
from rulztrainer.archs import arch_by_name
from rulztrainer.atomic import save_safetensors
from rulztrainer.config import STILL_FFN_TARGETS, TrainConfig
from rulztrainer.h3 import convert as C
from rulztrainer.h3 import model as M
from rulztrainer.trainer import Trainer

H3_TARGETS = list(arch_by_name("minimax_h3").default_targets)


def _shell(arch="minimax_h3", state_config=None):
    tr = Trainer.__new__(Trainer)
    tr.arch, tr.race_rows = arch_by_name(arch), None
    tr._resume_state_cache = ("key", {"config": state_config}) if state_config is not None else None
    return tr


def _file(path, names, layout="comfy_ab", config=None):
    """A LoRA file holding these modules (rank 2) in a layout, with or without the trainer's settings record."""
    state = {}
    for n in names:
        if layout == "comfy_ab":
            state[f"diffusion_model.{n}.lora_A.weight"] = torch.zeros(2, 4)
            state[f"diffusion_model.{n}.lora_B.weight"] = torch.zeros(4, 2)
        else:  # kohya, as musubi-tuner writes H3: lora_unet_blocks_0_attn_qkv_proj
            key = "lora_unet_" + n.replace(".", "_")
            state[f"{key}.lora_down.weight"] = torch.zeros(2, 4)
            state[f"{key}.lora_up.weight"] = torch.zeros(4, 2)
    meta = {"format": "pt"}
    if config is not None:
        meta["rulztrainer_config"] = json.dumps(config)
    save_safetensors(state, path, metadata=meta)
    return path


def _h3_names(blocks, refiner=False):
    names = [f"blocks.{i}.{m}" for i in blocks for m in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")]
    return names + (["token_refiner.blocks.0.attn.qkv_proj"] if refiner else [])


# ---------------------------------------------------------------- resume keeps the LoRA's blocks

def test_stills_only_h3_run_records_the_blocks_it_picked():
    cfg = TrainConfig()
    _shell()._h3_still_blocks(cfg, [])
    assert cfg.to_dict()["lora_blocks"] == "20-49"  # what a training state saves (save_state: cfg.to_dict())


def test_resume_state_keeps_the_blocks_the_run_picked():
    """The out-of-memory restart: config.yaml's empty lora_blocks and a state saved with 20-49. Before 4.46.0 the run
    made all 50 blocks and load_state refused (State has 120 LoRA modules but the model has 200)."""
    cfg = TrainConfig(resume_state="state_000400")
    tr = _shell(state_config=TrainConfig(lora_blocks="20-49").to_dict())
    tr._resume_layout(cfg)
    tr._still_layout(cfg, [])
    tr._h3_still_blocks(cfg, [])
    assert cfg.lora_blocks == "20-49"


def test_resume_from_keeps_the_blocks_its_file_records(tmp_path):
    path = _file(tmp_path / "job_000400.safetensors", _h3_names(range(20, 50)),
                 config={"lora_blocks": "20-49", "lora_targets": []})
    cfg = TrainConfig(resume_from=str(path))
    _shell()._resume_layout(cfg)
    assert cfg.lora_blocks == "20-49"


def test_resume_from_a_file_without_a_record_takes_its_h3_blocks(tmp_path):
    for layout in ("comfy_ab", "kohya"):  # (the text refiner's blocks are not the DiT's)
        part = _file(tmp_path / f"part_{layout}.safetensors", _h3_names(range(20, 50), refiner=True), layout)
        cfg = TrainConfig(resume_from=str(part))
        _shell()._resume_layout(cfg)
        assert cfg.lora_blocks == "20-49", layout
    gaps = _file(tmp_path / "gaps.safetensors", _h3_names([*range(0, 5), *range(20, 50)]))
    cfg = TrainConfig(resume_from=str(gaps))
    _shell()._resume_layout(cfg)
    assert cfg.lora_blocks == "0-4,20-49"
    whole = _file(tmp_path / "whole.safetensors", _h3_names(range(50)))
    cfg = TrainConfig(resume_from=str(whole))
    _shell()._resume_layout(cfg)
    assert cfg.lora_blocks == ""  # every block: nothing to keep out
    cfg = TrainConfig(resume_from=str(part))
    _shell("krea2")._resume_layout(cfg)  # another family: only what the file records
    assert cfg.lora_blocks == ""


def test_resume_layout_leaves_a_chosen_layout_alone(tmp_path):
    record = TrainConfig(lora_blocks="20-49").to_dict()
    for kw in (dict(lora_blocks="all"), dict(lora_blocks="10-30"), dict(race=True), dict(finetune=True)):
        cfg = TrainConfig(resume_state="state_000400", **kw)
        before = cfg.lora_blocks
        _shell(state_config=record)._resume_layout(cfg)
        assert cfg.lora_blocks == before, kw
    cfg = TrainConfig(resume_state="state_000400")
    _shell(state_config=TrainConfig().to_dict())._resume_layout(cfg)  # the run trained every block
    assert cfg.lora_blocks == ""
    cfg = TrainConfig(resume_state="state_000400")
    _shell(state_config={})._resume_layout(cfg)  # an old state without settings: as before
    assert cfg.lora_blocks == ""
    cfg = TrainConfig()
    _shell(state_config=record)._resume_layout(cfg)  # not a resume
    assert cfg.lora_blocks == ""
    cfg = TrainConfig(resume_from=str(tmp_path / "missing.safetensors"))
    _shell()._resume_layout(cfg)  # no file there (an expert pair's name): loading says what is wrong
    assert cfg.lora_blocks == ""


def test_stills_resume_without_clips_keeps_the_recorded_targets():
    """still_lora_targets on a run without clips made the feed-forward layers the LoRA; its resume makes them again
    (before 4.46.0 it kept lora_targets as set, every default group)."""
    record = TrainConfig(lora_targets=list(STILL_FFN_TARGETS), lora_blocks="1-3").to_dict()
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", resume_state="state_000400", lora_targets=H3_TARGETS,
                      still_lora_targets=list(STILL_FFN_TARGETS), still_lora_blocks="1-3")
    tr = _shell(state_config=record)
    tr._resume_layout(cfg)
    tr._still_layout(cfg, [])
    assert cfg.lora_targets == list(STILL_FFN_TARGETS) and cfg.lora_blocks == "1-3"


# ---------------------------------------------------------------- resume_from: how much of the file loads

class _Net(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.blocks = nn.ModuleList(nn.ModuleDict({"fc1": nn.Linear(4, 4), "fc2": nn.Linear(4, 4)}) for _ in range(n))


def _injected(blocks):
    names = [f"blocks.{i}.{m}" for i in blocks for m in ("fc1", "fc2")]
    return lora_mod.inject_lora(_Net(), 2, 2.0, ["fc1"], names=names)


def test_resume_cover_refuses_a_file_that_matches_nothing(tmp_path):
    path = _file(tmp_path / "other.safetensors", ["layers.0.attn.qkv"])
    inj = _injected(range(4))
    with pytest.raises(ValueError, match="matches none"):
        Trainer._check_resume_cover(inj, path, lora_mod.load_lora_weights(inj, path))


def test_resume_cover_names_partial_files(tmp_path, caplog):
    path = tmp_path / "two_blocks.safetensors"
    lora_mod.save_lora(_injected([2, 3]), path, fmt="comfy_ab")
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        wider = _injected(range(4))
        Trainer._check_resume_cover(wider, path, lora_mod.load_lora_weights(wider, path))
    assert any("4 of this run's 8 LoRA modules are not in" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        narrower = _injected([3])
        Trainer._check_resume_cover(narrower, path, lora_mod.load_lora_weights(narrower, path))
    assert any("2 of the 4 LoRA modules in" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        same = _injected([2, 3])
        Trainer._check_resume_cover(same, path, lora_mod.load_lora_weights(same, path))
    assert not caplog.records


def test_file_module_names_count_a_module_once(tmp_path):
    state = {"diffusion_model.blocks.0.fc1.lora_down.weight": torch.zeros(2, 4),  # both layouts of one module
             "diffusion_model.blocks.0.fc1.lora_up.weight": torch.zeros(4, 2),
             "lora_unet_blocks_0_fc1.lora_down.weight": torch.zeros(2, 4),
             "lora_unet_blocks_0_fc1.lora_up.weight": torch.zeros(4, 2),
             "lora_unet_blocks_0_fc1.alpha": torch.tensor(2.0),
             "transformer.blocks.1.fc2.lora_A.weight": torch.zeros(2, 4),
             "transformer.blocks.1.fc2.lora_B.weight": torch.zeros(4, 2)}
    save_safetensors(state, tmp_path / "f.safetensors", metadata={"format": "pt"})
    assert lora_mod.file_module_names(tmp_path / "f.safetensors") == {"blocks_0_fc1", "blocks_1_fc2"}


# ---------------------------------------------------------------- LoRA-off passes see the same silent audio

TINY = C.diffusers_config_to_port(dict(
    num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1, ffn_dim=64,
    in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40, freq_dim=256, time_embed_hidden_dim=56,
    time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0))


def _tiny_h3(seed=0):
    torch.manual_seed(seed)
    model = M.MiniMaxH3Transformer(**TINY).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    model.audio_silence = torch.randn(4, 32)
    return model


def test_same_placeholder_noise_replays_a_forward():
    model = _tiny_h3()
    x, enc = torch.randn(1, 24, 4, 4), torch.randn(1, 5, 40)
    with torch.no_grad():
        seed = M.placeholder_seed(model)
        first = model(x, 800.0, enc, None)
        assert model.audio_noise_seed == seed + 1
        assert not torch.equal(model(x, 800.0, enc, None), first)  # a fresh draw per forward, as before
        after = model.audio_noise_seed
        with M.same_placeholder_noise(model, seed):
            again = model(x, 800.0, enc, None)
        assert torch.equal(again, first)
        assert model.audio_noise_seed == after  # the run's own sequence carries on
    plain = nn.Linear(2, 2)  # a model without the placeholder: nothing to replay
    assert M.placeholder_seed(plain) is None
    with M.same_placeholder_noise(plain, None), M.same_placeholder_noise(plain, 3):
        pass
    assert not hasattr(plain, "audio_noise_seed")


def test_dop_pass_on_h3_compares_on_the_same_audio_rows():
    """A LoRA that changes nothing has a DOP loss of exactly 0. Before 4.46.0 the LoRA-off target and the LoRA-on
    prediction drew their own audio noise, so the loss was the audio context's difference."""
    model = _tiny_h3(1)
    names = arch_by_name("minimax_h3").lora_module_names(model, H3_TARGETS, None)
    inj = lora_mod.inject_lora(model, 4, 4.0, H3_TARGETS, names=names)  # lora_up starts at zero: no change
    tr = Trainer.__new__(Trainer)
    tr.arch, tr.dop_values = None, []
    latents = torch.randn(1, 24, 4, 4)
    dop = ([0], torch.randn(1, 5, 40), torch.ones(1, 5, dtype=torch.bool), torch.tensor([0.7]),
           torch.randn(1, 24, 4, 4))
    tr._dop_pass(model, inj, "cpu", latents, 1, dop, 1, SimpleNamespace(dop_weight=1.0))
    assert tr.dop_values == [0.0]


# ---------------------------------------------------------------- long sequences: the value rows past int32

def test_wide_value_view_is_copied(monkeypatch):
    qkv = torch.randn(2, 10, 3 * 8)
    _, _, v = qkv.split(8, dim=-1)
    assert M.view_extent(v) == 2 * 10 * 3 * 8 and not v.is_contiguous()
    assert M.materialize_wide_view(v) is v  # within the int32 range: no copy
    monkeypatch.setattr(M, "SDPA_INT32_EXTENT", 100)
    wide = M.materialize_wide_view(v)
    assert wide.is_contiguous() and torch.equal(wide, v)
    assert M.materialize_wide_view(wide) is wide


def test_attention_is_the_same_with_the_copy(monkeypatch):
    model = _tiny_h3(2)
    x, enc, audio = torch.randn(1, 24, 4, 6), torch.randn(1, 5, 40), torch.randn(1, 4, 32)
    with torch.no_grad():
        want = model(x, 500.0, enc, None, audio_states=audio)
        monkeypatch.setattr(M, "SDPA_INT32_EXTENT", 16)  # every layer's value rows copied
        got = model(x, 500.0, enc, None, audio_states=audio)
    assert torch.allclose(got, want, atol=1e-6)
