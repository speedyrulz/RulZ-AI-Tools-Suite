"""Export of an ACE-Step 1.5 LoRA: key names against the decoder, folded alpha, metadata, PEFT folder."""
import copy
import json
import warnings

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from rulzmusic.common.lora import inject_lora
from rulzmusic.families.acestep15 import export as ace_export
from rulzmusic.families.acestep15.export import ACE_PREFIX

from test_acestep15_stage import HIDDEN, tiny_model, tiny_stage

warnings.filterwarnings("ignore")

RANK, ALPHA = 4, 8.0


@pytest.fixture()
def trained():
    """A tiny stage with a LoRA whose A and B are random (alpha / rank = 2), and a copy of the untouched base model."""
    stage = tiny_stage(seed=7)
    base = copy.deepcopy(tiny_model(seed=7))  # same weights as the stage's model
    stage.load_trainable(None)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for m in stage.injected.values():
            m.lora_up.weight.copy_(torch.randn(m.lora_up.weight.shape, generator=g) * 0.05)
            m.lora_down.weight.copy_(torch.randn(m.lora_down.weight.shape, generator=g) * 0.2)
    return stage, base


def comfy_target(key: str) -> str:
    """ComfyUI's rule (comfy/lora.py): `base_model.model.<k>.lora_A.weight` patches `diffusion_model.decoder.<k>.weight`."""
    assert key.startswith(ACE_PREFIX)
    stem = key[len(ACE_PREFIX):].rsplit(".lora_", 1)[0]
    return f"diffusion_model.decoder.{stem}.weight"


def test_every_key_maps_to_a_decoder_linear_of_the_right_shape(trained):
    stage, base = trained
    state = stage.export(fmt="ace_peft")
    base_state = base.state_dict()
    decoder_linears = {n for n, m in base.decoder.named_modules()
                       if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj")}
    seen = set()
    for key, value in state.items():
        assert key.startswith(ACE_PREFIX) and key.endswith((".lora_A.weight", ".lora_B.weight"))
        assert "alpha" not in key
        name = key[len(ACE_PREFIX):].rsplit(".lora_", 1)[0]
        module = base.decoder.get_submodule(name)
        assert isinstance(module, nn.Linear), name
        out_f, in_f = module.weight.shape
        want = (RANK, in_f) if key.endswith("lora_A.weight") else (out_f, RANK)
        assert tuple(value.shape) == want, key
        # ComfyUI's mapping lands on a real weight of the full model (decoder is a submodule of the checkpoint model)
        target = comfy_target(key).removeprefix("diffusion_model.")
        assert target in base_state and base_state[target].shape == module.weight.shape
        seen.add(name)
    assert seen == decoder_linears and len(state) == 2 * len(decoder_linears)  # self- and cross-attention, both layers
    assert all(not k.startswith(("encoder.", "tokenizer.")) for k in state)


def test_alpha_over_rank_is_folded_into_lora_b(trained):
    stage, _ = trained
    state = stage.export(fmt="ace_peft")
    for name, m in stage.injected.items():
        a, b = state[f"{ACE_PREFIX}{name}.lora_A.weight"], state[f"{ACE_PREFIX}{name}.lora_B.weight"]
        assert a.dtype == torch.float32
        assert torch.equal(a, m.lora_down.weight.detach())
        assert torch.equal(b, m.lora_up.weight.detach() * (ALPHA / RANK))
    assert ALPHA / RANK == 2.0
    bf = ace_export.ace_peft_state_dict(stage.injected, torch.bfloat16)
    assert all(v.dtype == torch.bfloat16 for v in bf.values())


def test_folded_file_acts_like_the_trained_lora(trained):
    """Merge the exported A and B (scale 1) into the base decoder: the same output as the live LoRA model."""
    stage, base = trained
    state = stage.export(fmt="ace_peft")
    with torch.no_grad():
        for key, value in state.items():
            if key.endswith("lora_A.weight"):
                stem = key[len(ACE_PREFIX):].rsplit(".lora_", 1)[0]
                delta = state[f"{ACE_PREFIX}{stem}.lora_B.weight"] @ value
                base.decoder.get_submodule(stem).weight += delta
    g = torch.Generator().manual_seed(5)
    x, ctx = torch.randn(2, 9, 64, generator=g), torch.randn(2, 9, 128, generator=g)
    enc, t = torch.randn(2, 7, HIDDEN, generator=g), torch.tensor([0.3, 0.7])
    mask, emask = torch.ones(2, 9), torch.ones(2, 7)
    live = stage.model
    live.eval(), base.eval()
    with torch.no_grad():
        want = live.decoder(hidden_states=x, timestep=t, timestep_r=t, attention_mask=mask, encoder_hidden_states=enc,
                            encoder_attention_mask=emask, context_latents=ctx)[0]
        got = base.decoder(hidden_states=x, timestep=t, timestep_r=t, attention_mask=mask, encoder_hidden_states=enc,
                           encoder_attention_mask=emask, context_latents=ctx)[0]
        untouched = tiny_model(seed=7).decoder(hidden_states=x, timestep=t, timestep_r=t, attention_mask=mask,
                                               encoder_hidden_states=enc, encoder_attention_mask=emask,
                                               context_latents=ctx)[0]
    assert (want - untouched).abs().max() > 1e-4  # the LoRA does something
    assert torch.allclose(want, got, atol=1e-5)


def test_single_file_metadata(trained, tmp_path):
    stage, _ = trained
    path = tmp_path / "out" / "lora.safetensors"
    stage.export(fmt="ace_peft", path=path, trigger="rulz style")
    with safe_open(str(path), "pt") as f:
        meta = f.metadata()
        keys = set(f.keys())
    assert keys == set(stage.export(fmt="ace_peft"))
    assert meta["rulzmusic_base_model"] == "ACE-Step/acestep-v15-base"
    assert (meta["rulzmusic_variant"], meta["rulzmusic_stage"]) == ("base", "acoustic")
    assert (meta["rulzmusic_rank"], float(meta["rulzmusic_alpha"])) == ("4", 8.0)
    assert "folded into lora_B" in meta["rulzmusic_alpha_folded"]
    assert meta["rulzmusic_trainer"] == "RulZ Music Trainer" and meta["rulzmusic_trainer_version"]
    assert (float(meta["rulzmusic_inference_shift"]), meta["rulzmusic_inference_steps"]) == (1.0, "50")
    assert "kaiming" in meta["rulzmusic_lora_init"] and meta["rulzmusic_trigger"] == "rulz style"
    loaded = load_file(str(path))
    assert all(torch.equal(loaded[k], v) for k, v in stage.export(fmt="ace_peft").items())
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("variant, shift, steps", [("turbo", 3.0, "8"), ("sft", 1.0, "50")])
def test_inference_settings_per_variant(trained, tmp_path, variant, shift, steps):
    stage, _ = trained
    meta = ace_export.ace_peft_metadata(stage.injected, variant)
    assert (float(meta["rulzmusic_inference_shift"]), meta["rulzmusic_inference_steps"]) == (shift, steps)
    assert meta["rulzmusic_variant"] == variant


def test_peft_folder(trained, tmp_path):
    stage, base = trained
    folder = tmp_path / "adapter"
    assert stage.export(fmt="peft_folder", path=folder) == folder
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["peft_type"] == "LORA" and config["r"] == RANK and config["lora_alpha"] == RANK
    assert config["target_modules"] == ["k_proj", "o_proj", "q_proj", "v_proj"]
    assert "rank_pattern" not in config and "use_dora" not in config and config["bias"] == "none"
    weights = load_file(str(folder / "adapter_model.safetensors"))
    assert set(weights) == set(stage.export(fmt="ace_peft"))
    with pytest.raises(ValueError):
        stage.export(fmt="peft_folder")
    with pytest.raises(ValueError):
        stage.export(fmt="nope")

    peft = pytest.importorskip("peft")  # skipped where peft is not installed
    decoder = copy.deepcopy(base.decoder)
    wrapped = peft.PeftModel.from_pretrained(decoder, str(folder))
    g = torch.Generator().manual_seed(5)
    x, ctx = torch.randn(1, 9, 64, generator=g), torch.randn(1, 9, 128, generator=g)
    enc, t = torch.randn(1, 7, HIDDEN, generator=g), torch.tensor([0.4])
    kwargs = dict(hidden_states=x, timestep=t, timestep_r=t, attention_mask=torch.ones(1, 9),
                  encoder_hidden_states=enc, encoder_attention_mask=torch.ones(1, 7), context_latents=ctx)
    stage.model.eval(), wrapped.eval()
    with torch.no_grad():
        want = stage.model.decoder(**kwargs)[0]
        got = wrapped.get_base_model()(**kwargs)[0]
    assert torch.allclose(want, got, atol=1e-5)


def test_oft_does_not_export():  # LoRA and LoKr (with or without DoRA) do: tests/test_acestep15_adapters.py
    model = tiny_model()
    injected = inject_lora(model.decoder, 4, 4.0, ("q_proj",), kind="oft")
    with pytest.raises(ValueError):
        ace_export.ace_peft_state_dict(injected)
    with pytest.raises(ValueError):
        ace_export.ace_peft_state_dict({})
    stage = tiny_stage()
    with pytest.raises(ValueError):
        stage.export()  # nothing injected yet


def test_mixed_ranks_are_reported():
    model = tiny_model()
    injected = inject_lora(model.decoder, 4, 8.0, ("q_proj",))
    other = inject_lora(tiny_model().decoder, 2, 2.0, ("q_proj",))
    injected["layers.0.self_attn.q_proj"] = next(iter(other.values()))
    meta = ace_export.ace_peft_metadata(injected)
    assert "rulzmusic_rank_by_module" in meta
    assert ace_export.peft_adapter_config(injected)["rank_pattern"]
