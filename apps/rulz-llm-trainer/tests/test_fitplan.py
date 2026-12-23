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
    assert plan["suggestion"] == {"base_format": "int8", "max_tokens": 16384, "mode": "one", "fits": True,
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
    assert none == {"base_format": None, "max_tokens": None, "mode": None, "fits": False,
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


# ---------------------------------------------------------------------------------------------- two cards (M3)
QWEN3_14B = {"model_type": "qwen3", "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40,
             "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
             "tie_word_embeddings": False, "torch_dtype": "bfloat16"}


def _smi(*free):
    """Fake nvidia-smi rows of 16 GiB cards with the given free GiB."""
    return [{"index": i, "name": f"Card {i}", "total_gb": 16.0, "used_gb": round(16.0 - f, 2), "free_gb": f}
            for i, f in enumerate(free)]


def _gpus(mode, devices, **over):
    return {"gpus": {"mode": mode, "devices": devices, **over}}


def test_one_uses_devices_by_index_not_the_first_card_listed():
    cards = _smi(3.0, 15.5)  # card 0 is busy; the run is on card 1
    plan = _plan(cards=cards, **_gpus("one", [1]))
    assert plan["mode"] == "one" and plan["fits"] is True and plan["per_card"][0]["index"] == 1
    assert plan["budget_gb"] == 14.8 and "card 1" in plan["budget_source"]
    assert plan["per_card"][0]["free_gb"] == 15.5 and plan["per_card"][0]["layers"] is None
    busy = _plan(cards=cards, **_gpus("one", [0]))
    assert busy["fits"] is False and busy["budget_gb"] == 3.0 and busy["suggestion"]["fits"] is False
    assert [c["index"] for c in plan["cards"]] == [0, 1]  # every listed card stays in `cards`, as in 0.1.0


def test_a_card_nvidia_smi_does_not_list_is_a_warning_and_unknown():
    plan = _plan(cards=_smi(15.5), **_gpus("one", [3]))
    assert any("card 3" in w and "does not show" in w for w in plan["warnings"])
    assert plan["per_card"][0]["free_gb"] is None and plan["budget_gb"] == 14.8  # the vram limit stands in
    two = _plan(cards=_smi(15.5), **_gpus("two_copies", [0, 1], balance="even"))
    assert any("card 1" in w for w in two["warnings"]) and two["per_card"][1]["free_gb"] is None
    assert not any("does not show" in w for w in _plan(cards=[], **_gpus("one", [0]))["warnings"])  # 0.1.0 as it was


def test_two_copies_needs_every_card_and_counts_pinned_ram_per_copy():
    one = _plan(cards=_smi(15.5, 15.5))["per_format"]["int8"]
    both = _plan(cards=_smi(15.5, 15.5), **_gpus("two_copies", [0, 1]))
    assert both["fits"] is True and both["copies"] == 2 and [c["fits"] for c in both["per_card"]] == [True, True]
    assert both["per_format"]["int8"]["pinned_ram_gb"] == 2 * one["pinned_ram_gb"] == 9.0
    assert both["per_format"]["int8"]["fits_mode"] is True and both["per_format"]["bf16"]["fits_mode"] is False
    swap = {"memory": {"block_swap": 8}}  # both copies stream the swapped weights from one page-locked copy
    one8 = _plan(cards=_smi(15.5, 15.5), **swap)["per_format"]["int8"]["pinned_ram_gb"]
    both8 = _plan(cards=_smi(15.5, 15.5), **swap, **_gpus("two_copies", [0, 1]))["per_format"]["int8"]["pinned_ram_gb"]
    assert one8 > 4.5 + 1.0 and both8 == pytest.approx(9.0 + one8 - 4.5, abs=0.02)
    lopsided = _plan(cards=_smi(15.5, 9.0), **_gpus("two_copies", [0, 1]))  # the second card has too little free
    assert lopsided["fits"] is False and [c["fits"] for c in lopsided["per_card"]] == [True, False]
    assert lopsided["per_format"]["int8"]["fits_one_card"] is True  # devices[0] alone would
    assert lopsided["suggestion"]["mode"] != "two_copies" or lopsided["suggestion"]["fits"] is False
    assert lopsided["advice"].startswith("As configured it is not expected to fit")
    assert any("most steps hold one sample" in w for w in both["warnings"])  # 16384 per step < 2 x 16384


def test_two_copies_warning_goes_away_with_enough_tokens_per_step():
    plan = _plan(cards=_smi(15.5, 15.5), train={"tokens_per_step": 32768}, **_gpus("two_copies", [0, 1]))
    assert not any("hold one sample" in w for w in plan["warnings"])
    assert plan["step_hint"] == {"tokens_per_step": 32768, "max_tokens": 16384, "min_samples_per_step": 2,
                                 "suggested_tokens_per_step": None}
    short = _plan(cards=_smi(15.5, 15.5), **_gpus("two_copies", [0, 1]))["step_hint"]
    assert short["min_samples_per_step"] == 1 and short["suggested_tokens_per_step"] == 32768
    assert not any("hold one sample" in w for w in _plan(cards=_smi(15.5, 15.5))["warnings"])


def test_split_puts_a_14b_int8_at_16k_on_two_cards_where_one_does_not_fit():
    one = _plan(QWEN3_14B, cards=_smi(15.5, 15.5))
    assert one["fits"] is False and one["per_format"]["int8"]["fits_one_card"] is False
    assert one["suggestion"]["mode"] == "one" and one["suggestion"]["max_tokens"] < 16384  # one card: shorter only
    split = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1]))
    assert split["fits"] is True and split["mode"] == "split" and split["advice"] is None
    assert split["suggestion"] == {"base_format": "int8", "max_tokens": 16384, "mode": "split", "fits": True,
                                   "reason": "the config fits as it is"}
    a, ranges = split["assignment"], split["ranges"]
    assert len(a) == 40 and a == sorted(a) and set(a) == {0, 1} and ranges == [f"0-{a.count(0) - 1}", f"{a.count(0)}-39"]
    assert a.count(0) < a.count(1)  # the primary also holds the embeddings, the head and the loss head
    for row in split["per_card"]:
        assert row["fits"] is True and row["card_gb_estimate"] < 14.8 + 0.2 + 1e-6
    assert [r["layers"] for r in split["per_card"]] == ranges
    # the two-card estimate for the same model in two_copies does not fit (each copy needs a whole card)
    tc = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("two_copies", [0, 1]))
    assert tc["fits"] is False and tc["suggestion"]["mode"] == "split"
    assert "gpus.mode split" in tc["advice"] and "with gpus.mode split" in tc["suggestion"]["reason"]


def test_split_follows_each_cards_free_memory():
    even = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1]))["assignment"]
    skew = _plan(QWEN3_14B, cards=_smi(15.5, 13.0), memory={"vram_limit_gb": None},
                 **_gpus("split", [0, 1]))
    assert skew["fits"] is True and skew["assignment"].count(1) < even.count(1)  # the smaller card holds fewer layers
    swapped = _plan(QWEN3_14B, cards=_smi(13.0, 15.5), memory={"vram_limit_gb": None}, **_gpus("split", [0, 1]))
    assert swapped["assignment"].count(1) > skew["assignment"].count(1)
    assert swapped["per_card"][0]["card_gb_estimate"] <= 13.0 + 1e-6


def test_split_that_cannot_fit_says_so_with_numbers():
    plan = _plan(QWEN3_14B, cards=_smi(9.0, 9.0), memory={"vram_limit_gb": None}, **_gpus("split", [0, 1]))
    assert plan["fits"] is False and "do not fit" in plan["split_reason"] and "GiB" in plan["split_reason"]
    assert [c["fits"] for c in plan["per_card"]] != [True, True] and len(plan["assignment"]) == 40  # best effort shown
    assert plan["suggestion"]["fits"] is True and plan["suggestion"]["base_format"] in ("int8", "4bit")


def test_split_with_a_manual_plan_and_the_refusals():
    plan = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1], split_plan="cuda:0=0-14;cuda:1=15-39"))
    assert plan["ranges"] == ["0-14", "15-39"] and plan["fits"] is True
    bad = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1], split_plan="cuda:0=0-19"))
    assert bad["fits"] is False and bad["assignment"] == [] and "unassigned" in bad["split_reason"]
    shared = {**QWEN3_8B, "num_kv_shared_layers": 4}
    refused = _plan(shared, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1]))
    assert refused["fits"] is False and "KV-shared" in refused["split_reason"]
    assert any("KV-shared" in w for w in refused["warnings"])


def test_split_for_agrees_with_the_estimate():
    cards = _smi(15.5, 14.0)
    cfg = _cfg(**_gpus("split", [0, 1]))
    plan = fitplan.estimate(cfg, cards=cards, model=(QWEN3_14B, None, "config"))
    sp = fitplan.split_for(cfg, QWEN3_14B, [15.5, 14.0])
    assert sp["assignment"] == plan["assignment"] and sp["ranges"] == plan["ranges"] and sp["fits"] is True
    assert sp["reason"] == "" and [c["position"] for c in sp["per_card"]] == [0, 1]
    for row, p in zip(sp["per_card"], plan["per_card"]):
        assert row["layers"] == p["layers"] and row["fits"] is p["fits"]
        assert row["estimate_gb"] + fitplan.CONTEXT_GB == pytest.approx(p["card_gb_estimate"], abs=0.011)
        assert row["budget_gb"] <= 14.8 and row["n_layers"] == p["n_layers"]
        assert row["fixed_gb"] + row["layers_gb"] <= row["estimate_gb"]
    assert set(sp) == {"assignment", "ranges", "per_card", "fits", "reason"}
    # run time: the context already exists in the measured free memory
    runtime = fitplan.split_for(cfg, QWEN3_14B, [15.5, 14.0], context_gb=0.0)
    assert runtime["per_card"][0]["budget_gb"] == 14.8 and runtime["fits"] is True
    # no room: no exception, fits False and the reason
    full = fitplan.split_for(cfg, QWEN3_14B, [6.0, 6.0])
    assert full["fits"] is False and "do not fit" in full["reason"] and len(full["assignment"]) == 40
    # the cap applies to every card
    capped = fitplan.split_for(_cfg(memory={"vram_limit_gb": 11.0}, **_gpus("split", [0, 1])), QWEN3_14B, [15.5, 15.5])
    assert [r["budget_gb"] for r in capped["per_card"]] == [11.0, 11.0]


def test_split_parts_add_up_to_the_whole_model_estimate():
    cfg = _cfg(**_gpus("split", [0, 1]))
    whole = fitplan.per_format(fitplan.arch_of(QWEN3_8B), cfg, "int8", 16384)
    sp = fitplan.split_for(cfg, QWEN3_8B, [15.5, 15.5])
    layers = sum(r["layers_gb"] for r in sp["per_card"]) * GiB
    expect = whole["parts"]["layer_weights"] + whole["parts"]["lora_and_optimizer"]
    assert abs(layers - expect) < 0.02 * GiB
    one = sum(r["fixed_gb"] for r in sp["per_card"]) * GiB  # two cards each carry a transient, prefetch, shared inputs
    assert one > whole["parts"]["embeddings_and_head"] + whole["parts"]["shared_inputs"]


def test_the_one_card_numbers_and_the_0_1_0_fields_are_unchanged():
    plan = _plan(cards=_smi(15.5))
    assert plan["per_format"]["int8"]["peak_gb_estimate"] == pytest.approx(12.46, abs=0.1)
    assert plan["mode"] == "one" and plan["copies"] == 1 and plan["assignment"] == [] and plan["ranges"] == []
    assert plan["per_card"][0]["fits"] is True and plan["per_card"][0]["layers"] is None
    for key in ("per_format", "fits", "advice", "suggestion", "cards", "budget_gb", "budget_source", "warnings"):
        assert key in plan
    assert plan["per_format"]["int8"]["fits_mode"] == plan["per_format"]["int8"]["fits_one_card"]


def test_the_suggestion_mode_order_with_two_cards():
    # int8 at 16k does not fit a card with 9 GiB free, but 4bit might; with two big cards the config's mode comes first
    s = _plan(cards=_smi(15.5, 15.5), **_gpus("two_copies", [0, 1]))["suggestion"]
    assert s["mode"] == "two_copies" and s["reason"] == "the config fits as it is"
    s = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("two_copies", [0, 1]))["suggestion"]
    assert s["mode"] == "split"  # two_copies fails, split is tried before shorter lengths or 4bit
    s = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("split", [0, 1], balance="even"))["suggestion"]
    assert s["mode"] == "split" and s["fits"] is True


def test_split_is_never_suggested_with_block_swap():
    """config refuses gpus.mode split with memory.block_swap > 0, so the suggestion must not offer it."""
    plan = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), memory={"block_swap": 2}, **_gpus("two_copies", [0, 1]))
    assert plan["fits"] is False and plan["per_format"]["int8"]["fits_mode"] is False
    assert plan["suggestion"]["mode"] != "split" and "split" not in plan["suggestion"]["reason"]
    assert "split" not in (plan["advice"] or "")
    assert fitplan._modes_allowed(_cfg(memory={"block_swap": 2}, **_gpus("two_copies", [0, 1]))) == ["two_copies", "one"]
    assert fitplan._modes_allowed(_cfg(**_gpus("two_copies", [0, 1]))) == ["two_copies", "split", "one"]
    assert fitplan._modes_allowed(_cfg(memory={"block_swap": 2})) == ["one"]


def test_numeric_keep_blocks_counts_at_most_the_cards_layers():
    plan = "cuda:0=0-1;cuda:1=2-39"  # the primary holds only two layers
    cfg = lambda keep: _cfg(memory={"keep_blocks": keep}, **_gpus("split", [0, 1], split_plan=plan))  # noqa: E731
    two, five = (fitplan.split_for(cfg(k), QWEN3_14B, [15.5, 15.5]) for k in (2, 5))
    worst = fitplan.layer_transient(fitplan.arch_of(QWEN3_14B), "full_attention", 16384, 2048)
    assert five["per_card"][0]["fixed_gb"] == two["per_card"][0]["fixed_gb"]  # min(5, 2) == 2 on card 0
    gap = five["per_card"][1]["fixed_gb"] - two["per_card"][1]["fixed_gb"]
    assert gap == pytest.approx(3 * fitplan.KEPT_FRACTION * worst / GiB, abs=0.02)  # 5 against 2 on card 1
    auto = fitplan.split_for(_cfg(**_gpus("split", [0, 1], split_plan=plan)), QWEN3_14B, [15.5, 15.5])
    assert two["per_card"][0]["fixed_gb"] - auto["per_card"][0]["fixed_gb"] == pytest.approx(
        2 * fitplan.KEPT_FRACTION * worst / GiB, abs=0.02)
    # a card's estimate and fit follow the charged count: this plan fits only because card 0 has two layers
    tight = fitplan.split_for(_cfg(memory={"keep_blocks": 10, "vram_limit_gb": None}, **_gpus("split", [0, 1], split_plan=plan)),
                              QWEN3_14B, [15.5, 15.5])
    assert tight["per_card"][0]["estimate_gb"] < two["per_card"][0]["estimate_gb"] + 0.01


def test_min_samples_per_step_counts_full_length_samples():
    for tps, floor, suggested in ((16384, 1, 32768), (16385, 1, 32768), (32767, 1, 32768), (32768, 2, None),
                                  (40000, 2, None), (8000, 1, 32768)):
        hint = _plan(cards=_smi(15.5, 15.5), train={"tokens_per_step": tps}, **_gpus("two_copies", [0, 1]))["step_hint"]
        assert hint["min_samples_per_step"] == floor and hint["suggested_tokens_per_step"] == suggested, tps
