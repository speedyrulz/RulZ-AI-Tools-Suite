"""CPU tests of the M0 GPU measurement scripts: their parts (loss heads, family adapters, quantized experts, the
estimate maths) and a dry run of each script. No GPU is touched: conftest.py forces CUDA_VISIBLE_DEVICES=-1.

    CUDA_VISIBLE_DEVICES=-1 apps/rulz-llm-trainer/.venv/Scripts/python -m pytest apps/rulz-llm-trainer/spikes/gpu -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import _common
import families as fam
import layer_memory
import lossheads
import quality
import windows_check

HERE = Path(__file__).resolve().parent
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}


def test_no_gpu_visible():
    assert not torch.cuda.is_available(), "the tests must run with CUDA_VISIBLE_DEVICES=-1"


# ------------------------------------------------------------------------------------------------ loss heads


@pytest.mark.parametrize("softcap,scale", [(None, 1.0), (30.0, 1.0), (None, 16.0)])
def test_chunked_ce_matches_full(softcap, scale):
    torch.manual_seed(0)
    n, h, v = 70, 24, 300
    w = torch.randn(v, h)
    x = torch.randn(n, h)
    y = torch.randint(0, v, (n,))
    y[:5] = lossheads.IGNORE
    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ref = lossheads.full_ce_loss(x1, w, y, softcap, scale)
    got = lossheads.chunked_ce_loss(x2, w, y, chunk=16, softcap=softcap, logit_scale=scale)
    assert torch.allclose(ref, got, rtol=1e-5)
    ref.backward()
    got.backward()
    assert torch.allclose(x1.grad, x2.grad, rtol=1e-4, atol=1e-6)
    # sum reduction and the no-grad path agree too
    with torch.no_grad():
        s = lossheads.chunked_ce_loss(x, w, y, chunk=16, softcap=softcap, logit_scale=scale, reduction="sum")
    assert torch.allclose(s, ref * (y != lossheads.IGNORE).sum(), rtol=1e-5)


def test_chunk_checkpoint_keeps_no_logits_for_backward():
    """Autograd's saved tensors of the chunked loss are the chunk inputs only, never an [N, V] logits tensor: the
    checkpoint per chunk really frees the logits (the out-of-memory at 4096 tokens/chunk was one chunk's own transient)."""
    n, h, v, chunk = 256, 16, 1000, 32
    x = torch.randn(n, h, requires_grad=True)
    w = torch.randn(v, h)
    y = torch.randint(0, v, (n,))
    saved = []

    seen = set()

    def pack(t):  # unique storages only: the weight is saved once per chunk but is the same memory
        if t.untyped_storage().data_ptr() not in seen:
            seen.add(t.untyped_storage().data_ptr())
            saved.append(t.untyped_storage().nbytes())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = lossheads.chunked_ce_loss(x, w, y, chunk=chunk, softcap=30.0)
    chunked = sum(saved)
    saved.clear()
    seen.clear()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        lossheads.full_ce_loss(x, w, y, softcap=30.0)
    full = sum(saved)
    assert full > 2 * n * v * 4  # the unchunked loss keeps several fp32 [N, V] tensors
    assert chunked < full / 20 and chunked < n * v * 4 / 4, (chunked, full)  # inputs + weight, no logits
    loss.backward()


def test_chunked_ce_all_ignored_is_zero():
    x = torch.randn(8, 4, requires_grad=True)
    loss = lossheads.chunked_ce_loss(x, torch.randn(10, 4), torch.full((8,), lossheads.IGNORE), chunk=3)
    assert float(loss.detach()) == 0.0
    loss.backward()


# ------------------------------------------------------------------------------------------------ families


@pytest.mark.parametrize("key", list(fam.TINY))
def test_layer_loop_matches_text_model(key):
    """Our per-layer inputs reproduce the family's own TextModel.forward (hidden states, fp32, CPU)."""
    cfg, _ = fam.tiny_config_dict(key)
    tc = fam.text_config(cfg)
    _, _, model_cls = fam.family_classes(tc)
    torch.manual_seed(0)
    model = model_cls(tc).float().eval()
    fam.init_weights_(model)
    ids = torch.randint(0, tc.vocab_size, (1, 24))
    rot = fam.build_rotary(tc, torch.device("cpu"))
    kinds = fam.layer_kinds(tc)
    with torch.no_grad():
        ref = model(input_ids=ids).last_hidden_state
        h = model.embed_tokens(ids)
        if tc.model_type == "granite":
            h = h * tc.embedding_multiplier
        for i, layer in enumerate(model.layers):
            h = layer(h, **fam.make_inputs(tc, kinds[i], 24, torch.device("cpu"), rot, dtype=torch.float32).kwargs)
        h = model.norm(h)
    assert torch.allclose(h, ref, atol=1e-5, rtol=1e-4), (key, float((h - ref).abs().max()))


def test_kind_plan_hybrid_and_gemma():
    q, _ = fam.tiny_config_dict("qwen3_5")
    plan = fam.kind_plan(fam.text_config(q))
    assert [(p["kind"], p["index"], p["count"]) for p in plan] == [("linear_attention", 0, 3), ("full_attention", 3, 1)]
    g, _ = fam.tiny_config_dict("gemma4")
    plan = fam.kind_plan(fam.text_config(g))
    assert [(p["kind"], p["count"]) for p in plan] == [("sliding_attention", 2), ("full_attention", 1)]


@pytest.mark.parametrize("key,idx", [("qwen3", 0), ("qwen3_5", 3), ("qwen3_5_moe", 0), ("qwen3_5_moe", 3),
                                     ("gemma4", 0), ("gemma4_moe", 0), ("gemma4_moe", 2)])
@pytest.mark.parametrize("nested", [False, True])
def test_tiled_mlp_matches_untiled(key, idx, nested):
    """Tiled MLP / MoE block / experts: same output, same input and parameter gradients (fp32, tiny config; the uneven
    last slice and an outer checkpoint around the layer, as in the real step, included)."""
    import copy

    from torch.utils.checkpoint import checkpoint

    cfg, _ = fam.tiny_config_dict(key)
    tc = fam.text_config(cfg)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    kind = fam.layer_kinds(tc)[idx]
    base = fam.build_layer(tc, idx, dev, dtype=torch.float32)
    for p in base.parameters():
        p.requires_grad_(True)
    tiled = copy.deepcopy(base)
    names = fam.apply_tiled_mlp(tiled, 8)
    assert "mlp" in names and (("experts" in names) == (key == "gemma4_moe"))
    rot = fam.build_rotary(tc, dev)
    L = 21  # slices of 8, 8, 5
    kw = fam.make_inputs(tc, kind, L, dev, rot, dtype=torch.float32).kwargs
    x0 = torch.randn(1, L, tc.hidden_size)
    g = torch.randn(1, L, tc.hidden_size)
    res = []
    for layer in (base, tiled):
        x = x0.clone().requires_grad_(True)
        fn = lambda h: layer(h, **kw)  # noqa: E731
        y = checkpoint(fn, x, use_reentrant=False) if nested else fn(x)
        y.backward(g)
        res.append((y.detach(), x.grad, {n: p.grad for n, p in layer.named_parameters()
                                         if n.replace(".inner", "") and p.grad is not None}))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-5, rtol=1e-4)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-5, rtol=1e-4)
    gb = {n: v for n, v in res[0][2].items()}
    gt = {n.replace(".inner", ""): v for n, v in res[1][2].items()}
    assert gb.keys() == gt.keys() and len(gb) > 5
    for n in gb:
        assert torch.allclose(gb[n], gt[n], atol=1e-4, rtol=1e-3), n


def test_tiled_slices_do_nothing_extra_for_short_sequences_and_no_grad():
    lin = torch.nn.Linear(4, 4)
    t = fam.TiledSlices(lin, 8)
    x = torch.randn(1, 5, 4)
    assert torch.equal(t(x), lin(x))
    with torch.no_grad():
        assert torch.allclose(fam.TiledSlices(lin, 2)(x), lin(x), atol=1e-6)


def test_layers_use_sdpa_attention():
    for key in ("qwen3", "gemma4"):
        cfg, _ = fam.tiny_config_dict(key)
        tc = fam.text_config(cfg)
        layer = fam.build_layer(tc, 0, torch.device("cpu"))
        assert layer.self_attn.config._attn_implementation == "sdpa", key


def test_shipped_target_configs_parse_and_have_expected_shapes():
    """The six real target configs are on disk and give the layer structure the plan assumes."""
    expect = {"qwen3-8b": (36, {"full_attention": 36}), "granite-4.1-8b": (40, {"full_attention": 40}),
              "qwen3.6-27b": (64, {"linear_attention": 48, "full_attention": 16}),
              "gemma-4-31b": (60, None), "qwen3.6-35b-a3b": (40, {"linear_attention": 30, "full_attention": 10}),
              "gemma-4-26b-a4b": (30, None)}
    for name, (n, kinds) in expect.items():
        cfg, _ = fam.load_config_dict(name)
        tc = fam.text_config(cfg)
        assert tc.num_hidden_layers == n, name
        got = {p["kind"]: p["count"] for p in fam.kind_plan(tc)}
        if kinds is not None:
            assert got == kinds, (name, got)
        else:
            assert set(got) == {"sliding_attention", "full_attention"}, (name, got)
    moe = fam.text_config(fam.load_config_dict("qwen3.6-35b-a3b")[0])
    assert (moe.num_experts, moe.num_experts_per_tok) == (256, 8)
    gm = fam.text_config(fam.load_config_dict("gemma-4-26b-a4b")[0])
    assert (gm.num_experts, gm.top_k_experts) == (128, 8)
    info = fam.head_info(*[fam.load_config_dict("gemma-4-31b")[0]] * 1, fam.text_config(fam.load_config_dict("gemma-4-31b")[0]))
    assert info["softcap"] == 30.0 and info["tied"] and info["vocab"] == 262144


@pytest.mark.parametrize("key", ["qwen3", "qwen3_5_moe", "gemma4_moe"])
@pytest.mark.parametrize("fmt", ["int8", "4bit"])
def test_quantized_layer_close_to_bf16(key, fmt):
    cfg, _ = fam.tiny_config_dict(key)
    tc = fam.text_config(cfg)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    kinds = fam.layer_kinds(tc)
    idx = len(kinds) - 1
    layer = fam.build_layer(tc, idx, dev)
    rot = fam.build_rotary(tc, dev)
    kw = fam.make_inputs(tc, kinds[idx], 32, dev, rot).kwargs
    x = (torch.randn(1, 32, tc.hidden_size) * 0.5).bfloat16()
    with torch.no_grad():
        ref = layer(x, **kw).float()
    info = fam.quantize_layer(layer, fmt, dev, quant_min_dim=32)
    assert info["linears"] > 0
    if "moe" in key:
        assert info["expert_modules"] == 1
    with torch.no_grad():
        got = layer(x, **kw).float()
    # relative L2 error: a few percent for int8, up to ~0.5 for 4-bit through Gemma's re-normalizing post-norms on a
    # random tiny layer (the quantizers themselves are 0.7% / 9.5% on a plain matmul, measured separately)
    rel = float((got - ref).norm() / ref.norm())
    assert rel < (0.1 if fmt == "int8" else 0.6), (key, fmt, rel)
    assert fam.tensor_bytes(layer) < 0.75 * sum(p.numel() * 2 for p in fam.build_layer(tc, idx, dev).parameters())


def test_lora_attaches_to_quantized_moe_layer_and_trains():
    cfg, _ = fam.tiny_config_dict("qwen3_5_moe")
    tc = fam.text_config(cfg)
    dev = torch.device("cpu")
    layer = fam.build_layer(tc, 3, dev)
    fam.quantize_layer(layer, "int8", dev, 32)
    li = fam.attach_lora(layer, rank=8)
    assert li["n_wrapped"] >= 6 and any("shared_expert_gate" in s for s in li["skipped"])
    assert not any("experts" in n for n in fam.lora_target_names(layer, 8)[0])
    rot = fam.build_rotary(tc, dev)
    kw = fam.make_inputs(tc, "full_attention", 16, dev, rot).kwargs
    x = torch.randn(1, 16, tc.hidden_size).bfloat16().requires_grad_(True)
    layer(x, **kw).float().pow(2).mean().backward()
    from rulzllm.common import lora

    got = list(lora.lora_parameters(li["injected"]))  # the active adapter tensors (inactive kinds' are empty)
    assert got and all(p.grad is not None and torch.isfinite(p.grad).all() for p in got)
    assert sum(p.numel() for p in got) == li["lora_params"]


# ------------------------------------------------------------------------------------------------ estimate maths


def _fake_measurement(oom_len: int | None = None) -> dict:
    gib = 1 << 30
    lens = [4096, 8192]

    def kind(name, idx, count, weights, lora_params, extra):
        steps, shared = {}, {}
        for L in lens:
            if L == oom_len:
                steps[str(L)] = {"oom": True}
            else:
                steps[str(L)] = {"oom": False, "peak_fwd_extra": extra * L // 4096, "peak_bwd_extra": 2 * extra * L // 4096}
            shared[str(L)] = 0
        return {"kind": name, "index": idx, "count": count,
                "per_format": {"int8": {"weights_base_bytes": weights, "lora_params": lora_params, "steps": steps,
                                        "shared_bytes": shared}}}

    head = {"info": {"vocab": 1000, "hidden": 1024, "tied": False, "softcap": None, "logit_scale": 1.0},
            "weights_bytes": 1 * gib,
            "impl": {"chunked": {str(L): {"oom": False, "peak_extra": gib // 2} for L in lens}}}
    return {"config": "fake", "n_layers": 10, "layer_kinds": ["a"] * 6 + ["b"] * 4, "formats": ["int8"],
            "seq_lens": lens, "context": {"context_bytes": gib}, "head": head,
            "kinds": [kind("a", 0, 6, 1 * gib, 1000, gib // 4), kind("b", 6, 4, 2 * gib, 2000, gib // 2)]}


def test_estimate_one_card_and_split_numbers():
    gib = 1 << 30
    est = estimate_ = layer_memory.estimate_config(_fake_measurement(), 15.0, (15.0, 15.0))
    e = est["formats"]["int8"]["seq_lens"]["4096"]
    static = 6 * (1 * gib + 16 * 1000) + 4 * (2 * gib + 16 * 2000)
    layer_x = max(2 * (gib // 4), 2 * (gib // 2))  # max(fwd, bwd) extra of the worst kind
    expected = gib + static + 1 * gib + max(layer_x, gib // 2)  # context + layers + embedding/lm_head + transient max
    assert e["one_card"]["peak_bytes"] == expected
    assert e["one_card"]["conservative_bytes"] == gib + static + gib + layer_x + gib // 2
    assert e["fits_one_card"] == (expected <= 15 * gib)
    assert e["pinned_ram_bytes"] == 10 * 4096 * 1024 * 2
    two = e["two_cards"]
    assert two["layers_on_card0"] + two["layers_on_card1"] == 10
    assert max(two["card0"]["peak_bytes"], two["card1"]["peak_bytes"]) < e["one_card"]["peak_bytes"]
    # card 1 has no embedding / lm_head, card 0 has them
    assert two["card1"]["parts"]["embedding_and_lm_head"] == 0 and two["card0"]["parts"]["embedding_and_lm_head"] == gib
    assert estimate_ is est
    # the second length costs more transient memory
    assert est["formats"]["int8"]["seq_lens"]["8192"]["one_card"]["peak_bytes"] > e["one_card"]["peak_bytes"]


def test_estimate_split_weights_towards_the_bigger_card_and_flags_misfit():
    m = _fake_measurement()
    est = layer_memory.estimate_config(m, 15.0, (15.0, 5.0))
    two = est["formats"]["int8"]["seq_lens"]["4096"]["two_cards"]
    est_eq = layer_memory.estimate_config(m, 15.0, (15.0, 15.0))["formats"]["int8"]["seq_lens"]["4096"]["two_cards"]
    assert two["layers_on_card0"] > est_eq["layers_on_card0"]
    tiny = layer_memory.estimate_config(m, 15.0, (4.0, 4.0))["formats"]["int8"]["seq_lens"]["4096"]
    assert not tiny["fits_one_card"] and not tiny["fits_two_cards"]


def test_estimate_marks_unmeasurable_after_oom():
    est = layer_memory.estimate_config(_fake_measurement(oom_len=8192), 15.0, (15.0, 15.0))
    assert "not_measurable" in est["formats"]["int8"]["seq_lens"]["8192"]
    assert est["formats"]["int8"]["seq_lens"]["4096"]["fits_one_card"] in (True, False)
    assert "ran out of memory" in layer_memory.estimate_table(_fake_measurement(oom_len=8192), est)


# ------------------------------------------------------------------------------------------------ helpers


def test_pick_device_and_free_memory_guards(monkeypatch):
    with pytest.raises(SystemExit, match="--dry-run"):
        _common.pick_device(False)
    assert _common.pick_device(True).type == "cpu"
    assert _common.require_free_memory(torch.device("cpu"), 100) == float("inf")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (3 * (1 << 30), 16 * (1 << 30)))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "Fake GPU")
    with pytest.raises(SystemExit, match="refusing to start"):
        _common.require_free_memory(torch.device("cuda:0"), 15.0)
    assert abs(_common.require_free_memory(torch.device("cuda:0"), 2.0) - 3.0) < 1e-6


def test_preselect_gpu_sets_environment_in_a_fresh_process():
    code = ("import os,sys; sys.path.insert(0, r'%s'); import _common; "
            "_common.preselect_gpu(['--gpu','1']); "
            "print(os.environ['CUDA_DEVICE_ORDER'], os.environ['CUDA_VISIBLE_DEVICES']); "
            "os.environ['CUDA_VISIBLE_DEVICES']='0'; _common.preselect_gpu(['--dry-run']); "
            "print(os.environ['CUDA_VISIBLE_DEVICES'])" % HERE)
    env = {k: v for k, v in ENV.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60).stdout.split()
    assert out == ["PCI_BUS_ID", "1", "-1"]


def test_real_runs_refuse_without_a_gpu():
    for mod in (layer_memory, quality, windows_check):
        with pytest.raises(SystemExit, match="no CUDA device"):
            mod.main([])


# ------------------------------------------------------------------------------------------------ dry runs


def test_layer_memory_dry_run(tmp_path):
    assert layer_memory.main(["--dry-run", "--config", "qwen3", "qwen3_5_moe", "gemma4", "--tile-mlp", "0", "16",
                              "--out-dir", str(tmp_path)]) == 0
    out = tmp_path / "dry-run"
    for label in ("tiny-qwen3", "tiny-qwen3_5_moe", "tiny-gemma4"):
        m = json.loads((out / f"{label}.json").read_text(encoding="utf-8"))
        assert m["dry_run"] and set(m["formats"]) == {"bf16", "int8", "4bit", "bf16@tile16", "int8@tile16",
                                                      "4bit@tile16"}
        assert m["variants"]["int8@tile16"] == {"base": "int8", "tile_mlp": 16}
        assert (out / f"{label}.md").read_text(encoding="utf-8").count("DRY RUN") >= 1
        for k in m["kinds"]:
            for fmt, pf in k["per_format"].items():
                assert not pf["build_oom"] and pf["lora_params"] > 0 and pf["weights_base_bytes"] > 0
                assert pf["tile_mlp"] == (16 if "@tile16" in fmt else 0)
                assert bool(pf["tiled_modules"]) == ("@tile16" in fmt)
                for s in pf["steps"].values():
                    assert s["tile_mlp"] == pf["tile_mlp"]
                    assert s["oom"] is False and s["grad_is_finite"] and s["lora_params_with_grad"] > 0
                    assert s["time_fwd_s"] > 0 and s["time_bwd_s"] > 0 and s["peak_bwd_extra"] is None  # CPU
        assert m["head"]["impl"]["chunked"]["64"]["loss_finite"]
        assert "estimate" in m
    moe = json.loads((out / "tiny-qwen3_5_moe.json").read_text(encoding="utf-8"))
    by = {k["kind"]: k["per_format"] for k in moe["kinds"]}
    assert "| tile MLP |" in (out / "tiny-qwen3_5_moe.md").read_text(encoding="utf-8")
    assert by["full_attention"]["int8"]["weights_base_bytes"] < by["full_attention"]["bf16"]["weights_base_bytes"]
    assert by["full_attention"]["4bit"]["weights_base_bytes"] < by["full_attention"]["int8"]["weights_base_bytes"]
    # the offline estimate step re-reads the saved JSON
    again = tmp_path / "again"
    assert layer_memory.main(["--estimate-only", str(out), "--out-dir", str(again)]) == 0
    assert (again / "tiny-qwen3.md").exists()


def test_quality_dry_run(tmp_path):
    out = tmp_path / "quality.json"
    assert quality.main(["--dry-run", "--out", str(out)]) == 0
    res = json.loads((tmp_path / "quality.dry-run.json").read_text(encoding="utf-8"))
    assert res["dry_run"] and [r["format"] for r in res["formats"]] == ["bf16", "int8", "4bit"]
    for r in res["formats"]:
        assert r["after"]["loss"] < r["before"]["loss"] - 0.1, r["format"]  # the LoRA run learns the synthetic task
        assert r["quantized"]["linears"] > 0 or r["format"] == "bf16"
    gaps = {r["format"]: r["before"]["loss"] - res["formats"][0]["before"]["loss"] for r in res["formats"]}
    assert abs(gaps["int8"]) < 0.05 and "gap vs bf16" in res["table_markdown"]


def test_windows_check_dry_run(tmp_path):
    assert windows_check.main(["--dry-run", "--out", str(tmp_path / "w.json")]) == 0
    res = json.loads((tmp_path / "w.dry-run.json").read_text(encoding="utf-8"))
    status = {c["check"]: c["status"] for c in res["checks"]}
    assert res["summary"]["FAIL"] == 0
    assert status["lora 50 steps"] == "PASS" and status["gated deltanet (fla)"] == "PASS"
    assert status["environment"] == "SKIP" and status["triton"] == "SKIP"


@pytest.mark.parametrize("script,args", [("layer_memory.py", ["--config", "qwen3_5"]),
                                         ("windows_check.py", ["--only", "environment", "deltanet"])])
def test_scripts_run_as_programs(script, args, tmp_path):
    """The command lines the orchestrator will use, in a fresh process, without any env help but the -1 prefix."""
    extra = ["--out-dir", str(tmp_path)] if script == "layer_memory.py" else ["--out", str(tmp_path / "w.json")]
    r = subprocess.run([sys.executable, str(HERE / script), "--dry-run", *args, *extra], capture_output=True,
                       text=True, env=ENV, timeout=600, cwd=str(tmp_path))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
