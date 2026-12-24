"""The logits check's reference one layer at a time: the same logits as the whole fp32 model, and little held at once."""
from __future__ import annotations

import pytest
import torch

import rulzllm.export.logits as L
from rulzllm.export import ExportError
from rulzllm.export.streamed import load_streamed
from test_export_support import make_peft_adapter
from test_model_common import (hf_model, sample_ids, save_tiny_gemma4_multimodal, tiny_gemma4_moe, tiny_model,
                               tiny_qwen36)

FAMILIES = {
    "qwen3": lambda v: tiny_model(v),
    "qwen3 tied": lambda v: tiny_model(v, tie_word_embeddings=True),
    "qwen3.6": lambda v: tiny_qwen36(v, moe=False),
    "gemma4 moe": lambda v: tiny_gemma4_moe(v),
}


def _save(make, folder, tokenizer, dtype=torch.bfloat16, **kw):
    make(len(tokenizer)).to(dtype).save_pretrained(folder, **kw)
    tokenizer.save_pretrained(folder)
    return folder


@torch.no_grad()
def _same_logits(base, adapter):
    from peft import PeftModel

    whole, (lean, held) = hf_model(base), load_streamed(base)
    ids = sample_ids(whole.config.get_text_config().vocab_size, 40)
    assert not lean.training
    first = whole(input_ids=ids).logits
    for _ in range(2):  # (the second run reads the files again)
        assert torch.equal(lean(input_ids=ids).logits, first)
    whole, lean = (PeftModel.from_pretrained(m, str(adapter)).eval() for m in (whole, lean))
    with_adapter = whole(input_ids=ids).logits
    assert torch.equal(lean(input_ids=ids).logits, with_adapter)
    assert not torch.equal(first, with_adapter)
    return lean, held


@pytest.mark.parametrize("family", FAMILIES)
def test_streamed_base_gives_the_same_logits(family, tmp_path, tiny_tokenizer):
    base = _save(FAMILIES[family], tmp_path / "base", tiny_tokenizer)
    _same_logits(base, make_peft_adapter(base, tmp_path / "peft"))


def test_streamed_multimodal_and_sharded(tmp_path, tiny_tokenizer):
    save_tiny_gemma4_multimodal(tmp_path / "mm", tiny_tokenizer)
    text = r".*language_model.*\.(q_proj|up_proj|down_proj)"
    _same_logits(tmp_path / "mm", make_peft_adapter(tmp_path / "mm", tmp_path / "p1", targets=text))
    base = _save(tiny_model, tmp_path / "sharded", tiny_tokenizer, torch.float32, max_shard_size="60KB")
    assert len(list(base.glob("*.safetensors"))) > 1
    _same_logits(base, make_peft_adapter(base, tmp_path / "p2"))


def test_streamed_weights_are_gone_between_runs(tmp_path, tiny_tokenizer):
    make = lambda v: tiny_model(v, num_hidden_layers=6)  # noqa: E731
    base = _save(make, tmp_path / "base", tiny_tokenizer)
    lean, held = load_streamed(base)
    total = L.fp32_param_bytes(base)
    assert held < total / 2
    live = lambda: sum(p.untyped_storage().nbytes() for p in lean.parameters())  # noqa: E731
    idle, most = live(), 0
    assert idle < total / 50

    def look(*_):
        nonlocal most
        most = max(most, live())

    for layer in lean.model.layers:
        layer.mlp.register_forward_hook(look)
    with torch.no_grad():
        lean(input_ids=sample_ids(len(tiny_tokenizer)))
    assert idle < most <= held + idle
    assert live() == idle


def test_weights_used_outside_their_layer_are_refused(tmp_path, tiny_tokenizer):
    """A placeholder reads as NaN, so a model that uses a weight past its own unit cannot give a wrong verdict."""
    import numpy as np

    base = _save(tiny_model, tmp_path / "base", tiny_tokenizer)
    lean, _ = load_streamed(base)
    norm, weight = lean.model.norm, lean.model.layers[0].mlp.up_proj.weight
    norm.register_forward_hook(lambda m, a, out: out + weight.sum())
    ll = L.LlamaLogprobs(8, 4, np.ones((1, 8), dtype=np.int32), None, None)
    with pytest.raises(ExportError, match="NaN"):
        L.hf_logprobs(lean, ll, None)


def test_fused_experts_fall_back_to_the_whole_model(tmp_path, tiny_tokenizer):
    base = _save(lambda v: tiny_qwen36(v, moe=True), tmp_path / "base", tiny_tokenizer)
    assert load_streamed(base) is None


@pytest.mark.parametrize("change", ["only the head stored", "a weight missing"])
def test_weights_the_files_do_not_have_fall_back(change, tmp_path, tiny_tokenizer):
    from safetensors.torch import load_file, save_file

    tied = change == "only the head stored"
    base = _save(lambda v: tiny_model(v, tie_word_embeddings=tied), tmp_path / "base", tiny_tokenizer)
    file = base / "model.safetensors"
    tensors = load_file(file)
    if tied:
        tensors["lm_head.weight"] = tensors.pop("model.embed_tokens.weight")
    else:
        del tensors["model.layers.1.self_attn.q_proj.weight"]
    save_file({k: t.clone() for k, t in tensors.items()}, file, metadata={"format": "pt"})
    assert load_streamed(base) is None


def test_quantized_base_without_its_package_falls_back(tmp_path, tiny_tokenizer):
    import json

    base = _save(tiny_model, tmp_path / "base", tiny_tokenizer)
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "gptq", "bits": 4}
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert load_streamed(base) is None


def test_ram_needed_when_streamed(tiny_model_dir, monkeypatch):
    monkeypatch.setattr(L, "free_ram_bytes", lambda: 4 << 30)
    assert L.require_ram(tiny_model_dir, 1 << 30) == int((1 << 30) * L.RAM_HEADROOM) + L.RAM_STREAMED
    with pytest.raises(ExportError, match="one layer at a time"):
        L.require_ram(tiny_model_dir, 2 << 30)
