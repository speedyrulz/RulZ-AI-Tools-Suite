"""The logits check: pass for a real adapter, fail for a wrong one, RAM refusal, the number helpers."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

import rulzllm.export.logits as L
from rulzllm.export import ExportError, logits_check, to_gguf
from test_export_support import (build_real_tok_base, edit_adapter_config, have_converters, have_perplexity,
                                 make_peft_adapter, real_tokenizer_dir, write_fake_llama)

NEEDS = "needs llama.cpp's converters and llama-perplexity, and the real Qwen3 tokenizer files (RULZ_QWEN3_TOKENIZER)"


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    tok = real_tokenizer_dir()
    if tok is None or not have_converters() or not have_perplexity():
        pytest.skip(NEEDS)
    root = tmp_path_factory.mktemp("logits")
    base = build_real_tok_base(root / "base", tok)
    peft = make_peft_adapter(base, root / "peft", rank=4, alpha=8, b_std=0.05)
    return {"root": root, "base": base, "peft": peft, "cache": root / "cache",
            "gguf": to_gguf(peft, base, root / "good.gguf")}


def test_real_adapter_passes(real):
    res = logits_check(real["base"], real["peft"], real["gguf"], cache_dir=real["cache"], n_ctx=32, chunks=2)
    assert res["passed"], res
    assert res["gap"] <= 2 * res["G_effective"] and res["effect"] >= 100 * res["G_effective"]
    assert res["positions"] == 2 * 15 and res["mode"].startswith("exact") and res["prompts"]
    assert json.loads(json.dumps(res))["passed"] is True  # serialisable


def test_wrong_adapter_fails(real):
    """The GGUF is made from the same adapter with lora_alpha doubled: every layer's scale is x2 in the GGUF only,
    while HF + PEFT still use the real adapter."""
    wrong_peft = real["root"] / "wrong_peft"
    if not wrong_peft.exists():
        shutil.copytree(real["peft"], wrong_peft)
        edit_adapter_config(wrong_peft, lora_alpha=16)
    wrong_gguf = to_gguf(wrong_peft, real["base"], real["root"] / "wrong.gguf")
    res = logits_check(real["base"], real["peft"], wrong_gguf, cache_dir=real["cache"], n_ctx=32, chunks=2)
    assert not res["passed"]
    assert res["gap"] > res["gap_limit"], res


def test_no_binary_is_refused_with_a_report(real, tmp_path, monkeypatch):
    monkeypatch.delenv("RULZ_LLAMA_PERPLEXITY", raising=False)
    monkeypatch.setattr(L, "find_llama_cpp", lambda *a, **k: __import__("rulzllm.export.gguf", fromlist=["x"])
                        .find_llama_cpp(tmp_path / "empty", appdata=tmp_path / "x", fallback=None))
    with pytest.raises(ExportError, match="llama-perplexity not found"):
        logits_check(real["base"], real["peft"], real["gguf"], cache_dir=real["cache"])


def test_refuses_without_enough_ram(tiny_model_dir, tmp_path, monkeypatch):
    peft = make_peft_adapter(tiny_model_dir, tmp_path / "peft")
    ll = write_fake_llama(tmp_path / "ll", binary=True)  # a stand-in exe: the RAM check comes before any run
    monkeypatch.setattr(L, "free_ram_bytes", lambda: 1000)
    need = L.fp32_param_bytes(tiny_model_dir)
    assert need > 0
    with pytest.raises(ExportError, match=r"needs about \d+\.\d GiB of free RAM.*only \d+\.\d GiB is free"):
        logits_check(tiny_model_dir, peft, tmp_path / "a.gguf", llama_cpp_dir=ll, cache_dir=tmp_path / "c")
    monkeypatch.setattr(L, "free_ram_bytes", lambda: 10 * need)
    assert L.require_ram(tiny_model_dir) >= need  # enough RAM: no refusal


def test_fp32_param_bytes_counts_four_bytes_per_parameter(tiny_model_dir):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    assert L.fp32_param_bytes(tiny_model_dir) == 4 * sum(p.numel() for p in model.parameters())


def test_max_topk_gap_ignores_clamped_and_looks_only_at_hf_top_tokens():
    hf = np.log(np.array([[[0.5, 0.3, 0.2, 1e-9]]], dtype=np.float32))
    other = hf.copy()
    other[..., 3] = 5.0  # far outside the top 3 of HF: ignored with k=3
    assert L.max_topk_gap(hf, other, k=3) == 0.0
    other[..., 1] += 0.25
    assert L.max_topk_gap(hf, other, k=3) == pytest.approx(0.25)
    other[..., 0] = np.nan  # clamped by llama.cpp: skipped, not an error
    assert L.max_topk_gap(hf, other, k=3) == pytest.approx(0.25)


def test_judge_floor_cases():
    res = L.judge(g=1e-6, gap=1.5e-6, effect=1.0, resolution=2.4e-4)  # floor applies, gap within 2 x G
    assert res["g_floor_applied"] and res["G_effective"] == pytest.approx(1.2e-4)
    assert res["passed"] and res["verdict"] == "pass" and res["resolution"] == 2.4e-4

    res = L.judge(g=1e-6, gap=1e-4, effect=1.0, resolution=2.4e-4)  # between 2 x G and 2 x G_effective
    assert res["passed"] is True and res["verdict"] == "pass (at measurement resolution)"

    res = L.judge(g=1e-6, gap=1e-3, effect=1.0, resolution=2.4e-4)  # beyond the floor limit
    assert res["passed"] is False and res["verdict"] == "fail"

    res = L.judge(g=5e-4, gap=9e-4, effect=1.0, resolution=2.4e-4)  # G above the floor: no floor, plain pass
    assert not res["g_floor_applied"] and res["verdict"] == "pass"

    res = L.judge(g=1e-6, gap=1e-6, effect=1e-3, resolution=2.4e-4)  # adapter effect too small
    assert res["passed"] is False and res["verdict"] == "fail"
