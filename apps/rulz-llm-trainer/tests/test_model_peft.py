"""rulzllm.model.peft_io: our export loads in PEFT 0.22 with identical logits and exactly our module set; PEFT-made
adapters (regex rank / alpha patterns, rsLoRA) load into our LoRA. CPU, fp32 unless noted (golden tests of the M0
export spike, `spikes/export/test_golden_export.py`)."""
from __future__ import annotations

import json
import warnings

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open

from test_model_common import (DENSE, Info, hf_model, load_tiny, logits, lora_cfg, maxdiff, model_dir,  # noqa: F401
                               randomize, sample_ids)

FOLD_ATOL = 2e-5  # rsLoRA folded with an irrational sqrt(rank): B * sqrt(r) is rounded once (fp32 logits ~1e-1)


def _ours(model_dir, *, base_format="bf16", dtype=torch.float32, seed=0, **lora):
    from rulzllm.model import inject_lora

    loaded = load_tiny(model_dir, base_format, dtype=dtype)
    ls = inject_lora(loaded.model, lora_cfg(**lora), loaded.info)
    randomize(ls, seed=seed)
    return loaded, ls


def _peft_on(base, folder):
    return PeftModel.from_pretrained(base, str(folder)).eval()


def _peft_wrapped(pm) -> set[str]:
    from peft.tuners.lora import LoraLayer

    pre = "base_model.model."
    return {n[len(pre):] for n, m in pm.named_modules() if isinstance(m, LoraLayer)}


def _ids(loaded):
    return sample_ids(loaded.info.vocab, n=24, batch=2)


def test_layout_and_config_match_peft(model_dir, tmp_path):
    """Same tensor names, shapes and dtype as PEFT's own save_pretrained; same adapter_config.json keys and values
    (except the base path)."""
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir)
    ours = save_peft(ls, loaded.info, str(model_dir), tmp_path / "ours")
    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=8, lora_alpha=16, target_modules=list(DENSE),
                                                        task_type="CAUSAL_LM"))
    pm.save_pretrained(tmp_path / "peft")

    def shapes(folder):
        with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
            return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}

    assert shapes(ours) == shapes(tmp_path / "peft")
    a = json.loads((ours / "adapter_config.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "peft" / "adapter_config.json").read_text(encoding="utf-8"))
    assert set(a) == set(b)
    differ = {k for k in a if a[k] != b[k] and k not in ("base_model_name_or_path", "target_modules")}
    assert differ == set(), {k: (a[k], b[k]) for k in differ}
    assert sorted(a["target_modules"]) == sorted(b["target_modules"])
    assert a["base_model_name_or_path"] == str(model_dir)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_plain_export_identical_logits_in_peft(model_dir, tmp_path, dtype):
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir, dtype=dtype)
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / "a")
    ids = _ids(loaded)
    ours = logits(loaded.model, ids)
    pm = _peft_on(hf_model(model_dir, dtype), folder)
    assert _peft_wrapped(pm) == set(ls.layers)
    assert maxdiff(ours, logits(pm, ids)) == 0.0
    assert maxdiff(ours, logits(hf_model(model_dir, dtype), ids)) > 0.05  # the adapter really changes the outputs


@pytest.mark.parametrize("rank,exact", [(4, True), (8, False)])
def test_rslora_is_folded_into_plain_lora(model_dir, tmp_path, rank, exact):
    """rsLoRA exported as plain LoRA (use_rslora false, lora_B * sqrt(r)): PEFT and llama.cpp read it alike. With
    sqrt(rank) a power of two the fold is exact (max diff 0); otherwise within FOLD_ATOL."""
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir, rank=rank, alpha=2.0 * rank, rslora=True)
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / "rs")
    cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["use_rslora"] is False and cfg["r"] == rank and cfg["lora_alpha"] == 2 * rank
    ids = _ids(loaded)
    gap = maxdiff(logits(loaded.model, ids), logits(_peft_on(hf_model(model_dir), folder), ids))
    assert gap == 0.0 if exact else gap < FOLD_ATOL
    raw = ls.raw_state()  # the checkpoint form stays unfolded
    name = next(iter(ls.layers))
    with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
        b = f.get_tensor(f"base_model.model.{name}.lora_B.weight")
    assert torch.allclose(b, raw[f"{name}.lora_B"] * rank ** 0.5)


def test_exclusions_reach_peft(model_dir, tmp_path):
    """M0 fix 7a item 9: PEFT wraps exactly our modules (its suffix matching would otherwise take the excluded one;
    an extra wrapped module with B = 0 would not show in logits, so the set is compared)."""
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir, exclude=["layers.1.mlp.down_proj", "model.layers.0.self_attn.k_proj"])
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / "ex")
    cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert sorted(cfg["exclude_modules"]) == ["model.layers.0.self_attn.k_proj", "model.layers.1.mlp.down_proj"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "exclude_modules unused" or "missing keys" warning from PEFT
        pm = _peft_on(hf_model(model_dir), folder)
    assert _peft_wrapped(pm) == set(ls.layers) and len(ls.layers) == 12
    ids = _ids(loaded)
    assert maxdiff(logits(loaded.model, ids), logits(pm, ids)) == 0.0


@pytest.mark.parametrize("fmt", ["int8", "4bit"])
def test_quantized_base_matches_peft_on_dequantized_weights(model_dir, tmp_path, fmt):
    from rulzllm.common.quant import QuantLinear
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir, base_format=fmt, seed=3)
    assert all(isinstance(m.base, QuantLinear) for m in ls.layers.values())
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / fmt)
    deq = hf_model(model_dir)
    with torch.no_grad():
        for name, m in ls.layers.items():
            deq.get_submodule(name).weight.copy_(m.base.dequantized(torch.float32))
    ids = _ids(loaded)
    ours = logits(loaded.model, ids)
    gap = maxdiff(ours, logits(_peft_on(deq, folder), ids))
    assert gap < 2e-5  # CPU QuantLinear = dequantize then F.linear: PEFT's numbers on the dequantized weights
    assert maxdiff(ours, logits(_peft_on(hf_model(model_dir), folder), ids)) > gap  # quantization error is real


def test_head_and_embedding_lora_on_untied_model(model_dir, tmp_path):
    """lm_head / embed_tokens adapters (untied models only) export with PEFT's names and give PEFT's logits."""
    from rulzllm.model import LoraEmbedding, save_peft

    loaded, ls = _ours(model_dir, targets=["q_proj", "lm_head", "embed_tokens"])
    assert isinstance(ls.layers["model.embed_tokens"], LoraEmbedding)
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / "he")
    with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert "base_model.model.model.embed_tokens.lora_embedding_A" in keys
    assert not any("base_layer" in k for k in keys)  # factors only, no full embedding copy
    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM",
                                                        target_modules=["q_proj", "lm_head", "embed_tokens"]))
    pm.save_pretrained(tmp_path / "peft", save_embedding_layers=False)
    with safe_open(str(tmp_path / "peft" / "adapter_model.safetensors"), "pt") as f:
        assert set(f.keys()) == keys
    ids = _ids(loaded)
    loaded_pm = _peft_on(hf_model(model_dir), folder)
    assert _peft_wrapped(loaded_pm) == set(ls.layers)
    assert maxdiff(logits(loaded.model, ids), logits(loaded_pm, ids)) == 0.0


def test_gemma4_export_uses_the_multimodal_layout(tmp_path, tiny_tokenizer):
    """A Gemma 4 checkpoint is multimodal: AutoModelForCausalLM gives users Gemma4ForConditionalGeneration
    (model.language_model.*, plus a vision tower). Our export (trained on the text class) loads there with stock PEFT,
    gives our logits, and PEFT wraps no vision or audio module; load_peft reads that layout back into the text class."""
    from transformers import AutoModelForCausalLM

    from rulzllm.model import inject_lora, load_peft, save_peft
    from rulzllm.model.peft_io import to_multimodal_name

    from test_model_common import save_tiny_gemma4_multimodal

    folder = tmp_path / "gemma4"
    save_tiny_gemma4_multimodal(folder, tiny_tokenizer)
    loaded = load_tiny(folder, "bf16")
    ls = inject_lora(loaded.model, lora_cfg(), loaded.info)
    randomize(ls, seed=4)
    out = save_peft(ls, loaded.info, str(folder), tmp_path / "adapter")
    with safe_open(str(out / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    assert keys and all(k.startswith("base_model.model.model.language_model.layers.") for k in keys)
    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["exclude_modules"] and all("vision" in n or "audio" in n for n in cfg["exclude_modules"])

    user = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, use_kernels=False).eval()
    assert type(user).__name__ == "Gemma4ForConditionalGeneration"
    pm = _peft_on(user, out)
    wrapped = _peft_wrapped(pm)
    assert wrapped == {to_multimodal_name(n) for n in ls.layers}
    assert not any("vision" in n or "audio" in n for n in wrapped)
    ids = sample_ids(loaded.info.vocab, n=16, batch=2)
    ours = logits(loaded.model, ids)
    assert maxdiff(ours, logits(pm, ids)) <= 2e-5  # the fp32 rule (the multimodal class runs the same text model)

    again = load_tiny(folder, "bf16")
    back = load_peft(again.model, out)
    assert list(back.layers) == list(ls.layers)
    assert maxdiff(ours, logits(again.model, ids)) == 0.0


def test_save_peft_refuses_head_lora_on_tied_info(model_dir, tmp_path):
    from rulzllm.model import save_peft

    loaded, ls = _ours(model_dir, targets=["q_proj", "lm_head"])
    with pytest.raises(ValueError, match="tied"):
        save_peft(ls, Info(tied=True), str(model_dir), tmp_path / "x")


@pytest.mark.parametrize("rslora", [False, True])
def test_peft_made_adapter_loads_into_ours(model_dir, tmp_path, rslora):
    from rulzllm.model import load_peft

    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=8, lora_alpha=16, target_modules=list(DENSE),
                                                        use_rslora=rslora, task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    pm.eval().save_pretrained(tmp_path / "peft")
    loaded = load_tiny(model_dir, "bf16")
    ids = _ids(loaded)
    ls = load_peft(loaded.model, tmp_path / "peft")
    assert len(ls.layers) == 14 and all(m.rslora == rslora for m in ls.layers.values())
    got = logits(loaded.model, ids)
    assert maxdiff(got, logits(pm, ids)) == 0.0
    assert maxdiff(got, logits(hf_model(model_dir), ids)) > 0.05


def test_load_peft_reads_regex_rank_and_alpha_patterns(model_dir, tmp_path):
    """M0 fix 7a item 6: rank_pattern / alpha_pattern keys are regexes (PEFT's get_pattern_key), not suffixes."""
    from rulzllm.model import load_peft, save_peft

    rank_pattern = {r"layers\.1\.self_attn\.(q|k)_proj": 4}
    alpha_pattern = {r"layers\.\d+\.mlp\..*_proj": 4, r"o_proj": 64}
    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=8, lora_alpha=16, target_modules=list(DENSE),
                                                        rank_pattern=rank_pattern, alpha_pattern=alpha_pattern,
                                                        task_type="CAUSAL_LM"))
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    pm.eval().save_pretrained(tmp_path / "peft")
    loaded = load_tiny(model_dir, "bf16")
    ls = load_peft(loaded.model, tmp_path / "peft")
    assert ls.layers["model.layers.1.self_attn.q_proj"].rank == 4
    assert ls.layers["model.layers.0.self_attn.q_proj"].rank == 8
    assert ls.layers["model.layers.0.mlp.up_proj"].alpha == 4.0
    assert ls.layers["model.layers.1.self_attn.o_proj"].alpha == 64.0
    assert ls.layers["model.layers.0.self_attn.v_proj"].alpha == 16.0
    ids = _ids(loaded)
    got = logits(loaded.model, ids)
    assert maxdiff(got, logits(pm, ids)) == 0.0

    # and back out: per-layer ranks as rank_pattern (escaped full paths), per-layer scales folded into lora_B
    folder = save_peft(ls, loaded.info, str(model_dir), tmp_path / "again")
    cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["alpha_pattern"] == {} and len(cfg["rank_pattern"]) == 2
    re_pm = _peft_on(hf_model(model_dir), folder)
    assert maxdiff(got, logits(re_pm, ids)) < FOLD_ATOL


def test_load_peft_refuses_dora_and_mismatch(model_dir, tmp_path):
    from rulzllm.model import load_peft

    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], use_dora=True))
    pm.save_pretrained(tmp_path / "dora")
    with pytest.raises(ValueError, match="use_dora"):
        load_peft(load_tiny(model_dir, "bf16").model, tmp_path / "dora")

    pm = get_peft_model(hf_model(model_dir), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
    pm.save_pretrained(tmp_path / "q")
    cfg_path = tmp_path / "q" / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["target_modules"] = ["q_proj", "v_proj"]  # the config selects modules the file has no tensors for
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="v_proj"):
        load_peft(load_tiny(model_dir, "bf16").model, tmp_path / "q")
