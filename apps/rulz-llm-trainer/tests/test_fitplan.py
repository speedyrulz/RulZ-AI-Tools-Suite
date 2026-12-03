"""rulzllm.fitplan: the memory estimate from config.json alone, checked against M0's per-layer measurements and M1's
measured Qwen3-8B peak; the CLI on a local folder and on a (faked) hub repo; nvidia-smi parsing; the suggestion. No
weights, no GPU (nvidia-smi is faked), no torch."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from conftest import APP
from rulzllm import config as rcfg
from rulzllm import fitplan

GiB = 1024 ** 3

# config.json essentials of the M0 models (apps/rulz-llm-trainer/spikes/gpu/configs/*.json)
QWEN3_8B = {"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
            "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
QWEN36_27B = {"model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64,
    "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
    "tie_word_embeddings": False, "attn_output_gate": True, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16}}
GEMMA4_31B = {"model_type": "gemma4", "text_config": {
    "model_type": "gemma4_text", "hidden_size": 5376, "intermediate_size": 21504, "num_hidden_layers": 60,
    "num_attention_heads": 32, "num_key_value_heads": 16, "head_dim": 256, "vocab_size": 262144,
    "tie_word_embeddings": True, "sliding_window": 1024, "global_head_dim": 512, "num_global_key_value_heads": 4,
    "attention_k_eq_v": True, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
    "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 10}}

# M0 measured peak_bwd_extra of one int8 layer, GiB (_research/llm-trainer-m0/gpu/layer_memory_tiled/*.json)
M0_LAYERS = [
    (QWEN3_8B, "full_attention", 0, {8192: 1.974, 16384: 3.947, 24576: 5.919}),
    (QWEN3_8B, "full_attention", 2048, {8192: 1.382, 16384: 2.761, 24576: 4.138}),
    (QWEN36_27B, "full_attention", 0, {8192: 2.945, 16384: 5.886, 24576: 8.826}),
    (QWEN36_27B, "full_attention", 2048, {8192: 2.056, 16384: 4.105, 24576: 6.155}),
    (QWEN36_27B, "linear_attention", 0, {8192: 3.497, 16384: 6.990, 24576: 10.483}),
    (QWEN36_27B, "linear_attention", 2048, {8192: 2.607, 16384: 5.209, 24576: 7.810}),
    (GEMMA4_31B, "full_attention", 0, {8192: 4.833, 16384: 9.663}),
    (GEMMA4_31B, "full_attention", 2048, {8192: 3.677, 16384: 7.299, 24576: 10.921}),
    (GEMMA4_31B, "sliding_attention", 0, {8192: 4.336, 16384: 8.916}),
    (GEMMA4_31B, "sliding_attention", 2048, {8192: 3.020, 16384: 6.287, 24576: 9.805}),
]
# M0 Liger head peak_extra, bytes
M0_HEAD = [(QWEN3_8B, {8192: 279322624, 16384: 558645248, 24576: 915759104}),
           (QWEN36_27B, {8192: 379002880, 16384: 758005760, 24576: 1009868800}),
           (GEMMA4_31B, {8192: 399712256, 16384: 797327360, 24576: 1061773312})]


def _cfg(**over) -> rcfg.RunConfig:
    """The example config (Qwen3-8B, int8, 16k, LoRA r16 all-linear, tile 2048, offload, liger, vram 14.8)."""
    raw = rcfg.to_dict(rcfg.load(APP / "configs" / "qwen3-8b-re-example.yaml"))
    for sec, vals in over.items():
        if isinstance(vals, dict):
            raw[sec].update(vals)
        else:
            raw[sec] = vals
    return rcfg.from_dict(raw)


def _plan(config=QWEN3_8B, cards=(), **over):
    return fitplan.estimate(_cfg(**over), cards=list(cards), model=(config, None, "config"))


def test_qwen3_8b_int8_16k_estimate_is_within_10_percent_of_m1s_measured_peak():
    """M1, rented RTX 5060 Ti: Qwen3-8B int8, LoRA r16 all-linear, 16,384 tokens, tile 2048, offload, Liger, every
    layer checkpointed but one: peak 12.63 GiB allocated (13.46 reserved)."""
    plan = _plan()
    est = plan["per_format"]["int8"]["peak_gb_estimate"]
    assert abs(est / 12.63 - 1) < 0.10, est
    assert abs(plan["per_format"]["int8"]["card_gb_estimate"] - 13.46 - 0.2) < 0.5  # reserved + the context
    assert plan["per_format"]["int8"]["fits_one_card"] is True and plan["per_format"]["bf16"]["fits_one_card"] is False
    assert plan["suggestion"] == {"base_format": "int8", "max_tokens": 16384, "fits": True,
                                  "reason": "the config fits as it is"}
    assert plan["layers"] == 36 and plan["hidden"] == 4096 and plan["params_b"] == 8.19
    assert plan["note"] == "estimate; Check fit on the GPU measures it" and plan["confidence"] == "medium"
    assert plan["per_format"]["int8"]["pinned_ram_gb"] == 4.5  # 36 checkpointed 16k inputs (M0: 4.5)


def test_layer_bytes_and_lora_params_match_m0():
    a = fitplan.arch_of(QWEN3_8B)
    lins, experts = fitplan.layer_linears(a, "full_attention")
    norms = 2 * (2 * a.hidden + 2 * a.head_dim)
    assert sum(fitplan.linear_bytes(x, "int8") for x in lins) + norms == 193_110_528 and experts == 0  # M0 int8 layer
    assert abs(sum(fitplan.linear_bytes(x, "4bit") for x in lins) + norms - 0.101 * GiB) < 0.001 * GiB
    one = sum(16 * (x.fan_in + x.fan_out) for x in lins)
    assert one == 1_212_416  # M0's LoRA parameters per layer at rank 16
    assert _plan()["lora_params"] == 36 * one
    q36 = fitplan.arch_of(QWEN36_27B)
    assert sum(16 * (x.fan_in + x.fan_out) for x in fitplan.layer_linears(q36, "linear_attention")[0]) == 1_852_928
    assert sum(16 * (x.fan_in + x.fan_out) for x in fitplan.layer_linears(q36, "full_attention")[0]) == 1_736_704
    g = fitplan.arch_of(GEMMA4_31B)
    assert sum(16 * (x.fan_in + x.fan_out) for x in fitplan.layer_linears(g, "sliding_attention")[0]) == 2_027_520
    assert sum(16 * (x.fan_in + x.fan_out) for x in fitplan.layer_linears(g, "full_attention")[0]) == 2_105_344


@pytest.mark.parametrize("config,kind,tile,points", M0_LAYERS,
                         ids=[f"{c.get('model_type')}-{k}-tile{t}" for c, k, t, _ in M0_LAYERS])
def test_layer_transient_matches_m0(config, kind, tile, points):
    a = fitplan.arch_of(config)
    for tokens, gib in points.items():
        est = fitplan.layer_transient(a, kind, tokens, tile) / GiB
        assert abs(est / gib - 1) < 0.07, (tokens, est, gib)


@pytest.mark.parametrize("config,points", M0_HEAD, ids=["qwen3", "qwen3_5", "gemma4"])
def test_liger_head_matches_m0(config, points):
    a = fitplan.arch_of(config)
    for tokens, measured in points.items():
        assert abs(fitplan.head_transient(a, tokens, loss="liger", ce_chunk=1024) / measured - 1) < 0.01


def test_memory_settings_move_the_estimate():
    base = _plan()["per_format"]["int8"]
    untiled = _plan(memory={"tile_mlp": 0})["per_format"]["int8"]
    assert untiled["peak_gb_estimate"] > base["peak_gb_estimate"] + 1.0  # 3.95 vs 2.76 per layer at 16k
    no_offload = _plan(memory={"activation_offload": False})["per_format"]["int8"]
    assert no_offload["parts"]["checkpointed_inputs"] == 4.5 and no_offload["pinned_ram_gb"] == 0
    swapped = _plan(memory={"block_swap": 12})["per_format"]["int8"]
    assert swapped["parts"]["layer_weights"] < base["parts"]["layer_weights"] - 1.5
    assert swapped["pinned_ram_gb"] > base["pinned_ram_gb"] + 1.5
    kept = _plan(memory={"keep_blocks": 2})["per_format"]["int8"]
    assert kept["parts"]["kept_layers"] > 2.5
    short = _plan(data={"max_tokens": 8192})["per_format"]["int8"]
    assert short["peak_gb_estimate"] < base["peak_gb_estimate"] - 1.0


def test_suggestion_switches_format_then_length():
    assert _plan()["fits"] is True and _plan()["advice"] is None
    plan = _plan(model={"path": "x", "base_format": "bf16"})
    assert plan["suggestion"]["base_format"] == "int8" and plan["suggestion"]["max_tokens"] == 16384
    assert "bf16 does not fit" in plan["suggestion"]["reason"]
    assert plan["fits"] is False and "model.base_format int8 with data.max_tokens 16384" in plan["advice"]
    small = _plan(memory={"vram_limit_gb": 8.0})["suggestion"]
    assert small["fits"] is True and small["base_format"] == "4bit" and small["max_tokens"] < 16384
    none = _plan(QWEN36_27B)["suggestion"]
    assert none == {"base_format": None, "max_tokens": None, "fits": False,
                    "reason": "no base format fits even at 1024 tokens: try memory.block_swap or a smaller model"}


NVIDIA_SMI = """index, name, memory.total [MiB], memory.used [MiB]
0, NVIDIA GeForce RTX 5060 Ti, 16311 MiB, 410 MiB
1, NVIDIA GeForce RTX 4060 Ti, 16380 MiB, 9000 MiB
"""


def test_cards_from_nvidia_smi():
    cards = fitplan.parse_cards(NVIDIA_SMI)
    assert [c["index"] for c in cards] == [0, 1] and cards[0]["name"] == "NVIDIA GeForce RTX 5060 Ti"
    assert cards[0]["total_gb"] == 15.93 and cards[0]["free_gb"] == pytest.approx(15.53, abs=0.01)
    plan = _plan(cards=cards)
    assert plan["cards"][0]["fits"] == {"bf16": False, "int8": True, "4bit": True}
    assert plan["cards"][1]["fits"] == {"bf16": False, "int8": False, "4bit": False}  # 7.2 GiB free
    assert plan["budget_gb"] == 14.8 and plan["budget_source"].startswith("memory.vram_limit_gb")
    assert fitplan.parse_cards("") == [] and fitplan.parse_cards("garbage\n1, x, y, z\n") == []


def test_query_cards_without_nvidia_smi(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(fitplan.subprocess, "run", missing)
    assert fitplan.query_cards() == []


def test_unmeasured_family_and_moe_are_flagged():
    granite = {"model_type": "granite", "hidden_size": 4096, "intermediate_size": 12800, "num_hidden_layers": 40,
               "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 100352, "tie_word_embeddings": True}
    plan = _plan(granite)
    assert plan["confidence"] == "low" and "granite has no M0 measurement" in plan["warnings"][0]
    assert plan["per_format"]["int8"]["fits_one_card"] is True
    moe = {"model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144, "moe_intermediate_size": 768,
           "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48, "num_attention_heads": 32,
           "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936}
    plan = _plan(moe)
    assert plan["confidence"] == "low" and any("MoE" in w for w in plan["warnings"])
    assert plan["per_format"]["int8"]["weights_gb"] > 50  # 128 experts x 48 layers stay bf16


def test_cli_on_a_local_folder(tmp_path, tiny_model_dir, monkeypatch, capsys):
    """The tiny model folder: config.json and the safetensors header give the plan; no tensor is read."""
    from safetensors.numpy import load_file

    monkeypatch.setattr(fitplan, "query_cards", lambda: fitplan.parse_cards(NVIDIA_SMI))
    cfg = _cfg(model={"path": str(tiny_model_dir), "base_format": "int8"}, output_dir=str(tmp_path / "job"))
    path = tmp_path / "run.yaml"
    import yaml

    path.write_text(yaml.safe_dump(rcfg.to_dict(cfg)), encoding="utf-8")
    out = tmp_path / "plan" / "fit.json"
    assert fitplan.main([str(path), "--out", str(out)]) == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == plan
    n = sum(v.size for v in load_file(str(tiny_model_dir / "model.safetensors")).values())
    assert plan["params_source"] == "safetensors headers" and round(n / 1e9, 2) == plan["params_b"]
    assert set(plan["per_format"]) == {"bf16", "int8", "4bit"} and len(plan["cards"]) == 2
    for fmt in plan["per_format"].values():
        assert {"weights_gb", "peak_gb_estimate", "fits_one_card"} <= set(fmt)
    assert {"model", "layers", "hidden", "params_b", "per_format", "suggestion", "cards", "note"} <= set(plan)
    assert plan["layers"] == 2 and plan["hidden"] == 64 and not (tmp_path / "job").exists()


def test_cli_hub_reads_config_and_index_only_at_the_revision(tmp_path, monkeypatch):
    import huggingface_hub

    files = {"config.json": QWEN3_8B,
             "model.safetensors.index.json": {"metadata": {"total_size": 16_381_470_720}, "weight_map": {}}}
    asked = []

    def fake_download(repo_id, filename, revision=None, **kw):
        asked.append((repo_id, filename, revision))
        if filename not in files:
            raise FileNotFoundError(filename)
        p = tmp_path / "dl" / filename
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(files[filename]), encoding="utf-8")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(fitplan, "query_cards", lambda: [])
    plan = fitplan.estimate(_cfg(model={"path": "Qwen/Qwen3-8B", "revision": "abc123"}))
    assert asked == [("Qwen/Qwen3-8B", "config.json", "abc123"),
                     ("Qwen/Qwen3-8B", "model.safetensors.index.json", "abc123")]
    assert plan["params_b"] == 8.19 and plan["params_source"] == "safetensors index" and plan["revision"] == "abc123"
    assert plan["budget_source"] == "memory.vram_limit_gb" and plan["cards"] == []
    # a single-file repo has no index: the count comes from the config
    del files["model.safetensors.index.json"]
    plan = fitplan.estimate(_cfg(model={"path": "Qwen/Qwen3-8B"}))
    assert plan["params_source"] == "config" and plan["params_b"] == 8.19


def test_cli_error_exits_1(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    def offline(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    import yaml

    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(rcfg.to_dict(_cfg(model={"path": "nobody/nothing"}))), encoding="utf-8")
    out = tmp_path / "fit.json"
    assert fitplan.main([str(path), "--out", str(out)]) == 1
    assert "cannot get config.json of nobody/nothing" in capsys.readouterr().err
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False


def test_fitplan_does_not_import_torch(tmp_path):
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from rulzllm import fitplan, config; "
            "cfg = config.load(sys.argv[2]); "
            "fitplan.estimate(cfg, cards=[], model=(json.loads(sys.argv[3]), None, 'config')); "
            "print('torch' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code, str(APP), str(APP / "configs" / "qwen3-8b-re-example.yaml"),
                        json.dumps(QWEN3_8B)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip() == "False"
