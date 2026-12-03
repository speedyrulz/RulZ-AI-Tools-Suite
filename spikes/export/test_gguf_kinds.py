"""Part 2 of M0.3: which adapter kinds reach GGUF through llama.cpp's convert_lora_to_gguf.py, and whether llama.cpp
then gives HF+PEFT's next-token log-probs. Runs the whole matrix once (kinds.py, about 3 minutes on CPU).

Tests that need the llama.cpp CPU binary (llama-perplexity) skip with a reason when it is missing; the conversion
checks run regardless."""
from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

import kinds
from llama_logits import find_binary, read_logits_file

TOL = 1e-3  # proposed M1 tolerance (exact mode): max |log p diff| over HF's top-10 tokens, nats
BINARY = find_binary()
needs_binary = pytest.mark.skipif(BINARY is None, reason="no CPU llama-perplexity under C:/coding/llama.cpp/build "
                                                         "(set RULZ_LLAMA_PERPLEXITY to its path)")

MATCHING = ["lora", "peft_lora", "rslora_plain_scale", "pissa", "lm_head_embed", "moe_attn", "moe_experts_own_writer"]


@pytest.fixture(scope="module")
def matrix():
    return kinds.main(None, logits_check=True)


@pytest.mark.parametrize("kind", MATCHING)
def test_kind_converts_without_drops(matrix, kind):
    r = matrix["kinds"][kind]
    assert r["made"] and r["converts"], r.get("converter_log_tail")
    assert r["dropped_modules"] == []
    split = 2 if kind == "moe_experts_own_writer" else 0  # each layer's gate_up stem becomes gate + up pairs
    assert r["lora_pairs_out"] == r["modules_in"] + split


@needs_binary
@pytest.mark.parametrize("kind", MATCHING)
def test_kind_logits_match_hf(matrix, kind):
    r = matrix["kinds"][kind]
    assert r["loads_in_llama"], r.get("llama_error")
    lg = r["logits"]
    assert lg["max_abs_topk_logprob_diff"] < TOL
    assert lg["adapter_effect_max_abs_topk"] > 100 * TOL  # the adapter really moves the outputs


@needs_binary
def test_base_noise_floor(matrix):
    for base in ("dense", "dense_tied", "moe"):
        assert matrix["base_noise_floor"][base]["max_abs_topk_logprob_diff"] < TOL


@needs_binary
def test_rslora_converts_but_is_applied_at_the_wrong_scale(matrix):
    """The converter ignores use_rslora; llama.cpp scales by alpha / r. Silent: converts, loads, wrong outputs."""
    r = matrix["kinds"]["rslora"]
    assert r["converts"] and r["dropped_modules"] == [] and r["loads_in_llama"]
    assert r["logits"]["max_abs_topk_logprob_diff"] > 100 * TOL


def test_dora_is_refused(matrix):
    r = matrix["kinds"]["dora"]
    assert not r["converts"] and "lora_magnitude_vector" in r["converter_log_tail"]


def test_lokr_is_refused(matrix):
    r = matrix["kinds"]["lokr"]
    assert not r["converts"] and "lora_alpha" in r["converter_log_tail"]


def test_routed_experts_are_refused_by_the_converter(matrix):
    r = matrix["kinds"]["moe_experts"]
    assert not r["converts"] and "Unprocessed experts" in r["converter_log_tail"]


def test_pissa_conversion_is_exact_in_hf(matrix):
    r = matrix["kinds"]["pissa"]
    assert r["pissa_conversion_max_abs_diff_hf"] < 1e-4
    assert r["adapter_config"]["r"] == 2 * kinds.RANK and r["adapter_config"]["lora_alpha"] == 2 * kinds.ALPHA


@needs_binary
def test_tied_embeddings_break_in_llama(matrix):
    """On a tied-embedding base: an lm_head LoRA converts but llama.cpp refuses the file; an embed_tokens LoRA
    converts and then crashes llama.cpp (GGML_ASSERT in the output matmul, which shares token_embd)."""
    head = matrix["kinds"]["lm_head_embed_tied"]
    assert head["converts"] and head["loads_in_llama"] is False and "output.weight" in head["llama_error"]
    emb = matrix["kinds"]["embed_tied"]
    assert emb["converts"] and emb["loads_in_llama"] is False and "ASSERT" in emb["llama_error"]


@needs_binary
def test_expert_tensors_matter(matrix):
    """Without the appended expert tensors the same adapter misses HF by a lot: the expert LoRA is really applied."""
    r = matrix["kinds"]["moe_experts_own_writer"]
    assert r["logits_without_expert_tensors"]["max_abs_topk_logprob_diff"] > 100 * TOL


def test_peft_full_embedding_copies(matrix):
    """PEFT saves full copies of a targeted lm_head / embed_tokens (save_embedding_layers): ~300 MB here."""
    r = matrix["kinds"]["lm_head_embed"]
    assert len(r["full_base_copies_in_adapter"]) == 2 and r["adapter_file_mb"] > 100


def test_expert_layout_matches_peft_delta(matrix):
    """expert_gguf.per_expert reproduces PEFT's own get_delta_weight for both nested ParamWrappers."""
    from peft.tuners.lora.layer import ParamWrapper

    from expert_gguf import per_expert

    pm = kinds.hf_model_for("moe_experts_own_writer", kinds.WORK / "kinds" / "moe_experts_own_writer")
    n = 0
    for _, mod in pm.named_modules():
        if isinstance(mod, ParamWrapper):
            a, b = per_expert(mod.lora_A["default"].weight.detach(), mod.lora_B["default"].weight.detach(),
                              mod.num_experts)
            ours = torch.einsum("eor,eri->eoi", b, a) * mod.scaling["default"]
            want = mod.get_delta_weight("default")
            assert want.shape == mod.get_param().shape
            assert torch.allclose(ours, want, atol=1e-6)
            n += 1
    assert n == 4


def test_logits_file_decoder(tmp_path):
    """read_logits_file decodes llama-perplexity's format (header, tokens, uint16 log-probs)."""
    n_ctx, n_vocab, n_chunk = 4, 5, 1
    first = n_ctx // 2
    nv = 2 * ((n_vocab + 1) // 2) + 4
    logits = np.array([1.0, 3.0, -20.0, 0.5, 2.0], dtype=np.float32)
    mx, mn = logits.max(), max(logits.min(), logits.max() - 16)
    lse = np.log(np.exp(logits - mx).sum())
    scale = (mx - mn) / 65535
    row = np.zeros(nv, dtype=np.uint16)
    row[:4] = np.frombuffer(struct.pack("<ff", scale, mn - mx - lse), dtype=np.uint16)
    row[4:4 + n_vocab] = [round((x - mn) / scale) if x > mn else 0 for x in logits]
    raw = b"_logits_" + struct.pack("<iii", n_ctx, n_vocab, n_chunk) + np.arange(n_ctx, dtype=np.int32).tobytes()
    raw += row.tobytes() * (n_ctx - 1 - first)
    f = tmp_path / "l.bin"
    f.write_bytes(raw)
    ll = read_logits_file(f)
    want = logits - mx - lse
    got = ll.logp[0, 0]
    assert np.isnan(got[2])  # more than 16 nats below the top: clamped
    assert np.allclose(got[[0, 1, 3, 4]], want[[0, 1, 3, 4]], atol=scale)
    assert ll.tokens.tolist() == [[0, 1, 2, 3]]
