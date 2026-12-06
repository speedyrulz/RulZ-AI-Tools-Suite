"""Intruder-dimension reduction: detection equal to PEFT's, the exact new change, every LoRA layout read back, the
refusals, the status file and the command line. CPU only, small matrices, the base model faked."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import ckptnames, lora
from rulztrainer import intruders as I
from rulztrainer import soup as S

OUT, IN = 64, 48
TOP_K, NITER = 3, 8  # (small: the planted intruder is far above the threshold)


# ---------------------------------------------------------------- PEFT's functions, the reference
# From PEFT's src/peft/tuners/lora/intruders.py (v0.22.0), Apache-2.0, Copyright 2025-present the HuggingFace Inc. team.


def peft_calc_intruder_ids(W, W_merged, top_k, threshold_epsilon):
    U_base, _S_base, _V_base = torch.linalg.svd(W, full_matrices=False)
    U_merged, S_merged, V_merged = torch.linalg.svd(W_merged, full_matrices=False)
    cos_sim = (U_merged.T @ U_base).abs().max(dim=1).values
    intruder_idcs = torch.where(cos_sim[:top_k] < threshold_epsilon)[0].tolist()
    return intruder_idcs, U_merged, S_merged, V_merged


def peft_detect_via_lowrank(W, W_merged, top_k, niter, threshold_epsilon):
    U_base, _S_base, _V_base = torch.svd_lowrank(W, q=top_k, niter=niter)
    U_merged, _S_merged, _V_merged = torch.svd_lowrank(W_merged, q=top_k, niter=niter)
    cos_sim = (U_merged.T @ U_base).abs().max(dim=1).values
    intruder_idcs = torch.where(cos_sim < threshold_epsilon)[0].tolist()
    return intruder_idcs


def peft_mitigated(W, dW, top_k, threshold, lam, lowrank, niter, seed):
    """PEFT's W_mitigated for one layer (before its truncation to the adapter's rank), and the intruders found."""
    W_merged = W + dW
    if lowrank:
        torch.manual_seed(seed)
        if not peft_detect_via_lowrank(W, W_merged, top_k, niter, threshold):
            return W_merged, []
    idx, U, S, V = peft_calc_intruder_ids(W, W_merged, top_k, threshold)
    if not idx:
        return W_merged, []
    S_diag = torch.diag(S)
    B_I = U[:, idx] @ S_diag[idx, :].sqrt()  # (PEFT: the square root of a diagonal matrix's rows)
    A_I = S_diag[:, idx].sqrt() @ V[idx, :]
    return W_merged + (lam - 1) * (B_I @ A_I), idx


# ---------------------------------------------------------------- fixtures


def spectrum_weight(out, inn, seed, top=10.0, decay=0.8):
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(out, inn, generator=g))[0]
    V = torch.linalg.qr(torch.randn(inn, inn, generator=g))[0]
    S = top * decay ** torch.arange(inn).float()
    return (U * S) @ V.T, U, V


def unit(n, seed):
    v = torch.randn(n, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


NAMES = ("layers.0.attn.q", "layers.0.attn.k", "layers.1.ffn.up")


def base_weights():
    return {n: spectrum_weight(OUT, IN, seed)[0] for seed, n in enumerate(NAMES, 1)}


def make_spec():
    """{module: (down, up, alpha)}: q a planted intruder (rank 4, scale 0.5), k aligned with the base's top direction
    (rank 2), up a tiny random change (rank 3)."""
    g = torch.Generator().manual_seed(7)
    _, U, V = spectrum_weight(OUT, IN, 2)
    q_alpha, q_rank = 2.0, 4
    down = torch.randn(q_rank, IN, generator=g) * 0.01
    up = torch.randn(OUT, q_rank, generator=g) * 0.01
    down[0], up[:, 0] = unit(IN, 11), 14.0 * unit(OUT, 12) / (q_alpha / q_rank)
    k_down = torch.zeros(2, IN)
    k_up = torch.zeros(OUT, 2)
    k_down[0], k_up[:, 0] = V[:, 0], 0.3 * U[:, 0]
    return {NAMES[0]: (down, up, q_alpha),
            NAMES[1]: (k_down, k_up, 2.0),
            NAMES[2]: (torch.randn(3, IN, generator=g) * 0.01, torch.randn(OUT, 3, generator=g) * 0.01, 1.5)}


def stub(rank, alpha, down, up):
    parts = {"lora_down": down, "lora_up": up}
    return SimpleNamespace(kind="lora", alpha=float(alpha), rank=rank, factor=8, trainable=True,
                           adapter_params=lambda parts=parts: parts)


def write_lora(path, spec, fmt="comfy", dtype=torch.float32, meta=None):
    stubs = {n: stub(d.shape[0], a, d, u) for n, (d, u, a) in spec.items()}
    lora.save_lora(stubs, path, metadata=meta, dtype=dtype, fmt=fmt)
    return path


def rewrite_meta(path, **extra):
    meta = lora.read_metadata(path)
    meta.update(extra)
    save_file(load_file(str(path)), str(path), metadata=meta)


def fake_model(weights):
    root = nn.Module()
    for name, w in weights.items():
        parent = root
        *path, leaf = name.split(".")
        for p in path:
            if p not in parent._modules:
                parent.add_module(p, nn.Module())
            parent = parent._modules[p]
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
        lin.weight.data = w.clone()
        parent.add_module(leaf, lin)
    return root


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run folder holding a config.yaml, and the base-model loader replaced by the fake weights. `seen` records the
    status file's state at the time the model loads."""
    (tmp_path / "config.yaml").write_text("job_name: t\n", encoding="utf-8")
    seen = {"loads": 0, "state": None, "status": None}

    def fake_load(cfg, quant=None, log_fn=None):
        seen["loads"] += 1
        if seen["status"]:
            seen["state"] = json.loads(Path(seen["status"]).read_text(encoding="utf-8"))["state"]
        return fake_model(base_weights()), {"model": "fake-model", "quant": quant or "auto"}

    monkeypatch.setattr(I, "load_base_model", fake_load)
    return SimpleNamespace(dir=tmp_path, seen=seen)


def reduce(run, path, status=None, **kw):
    kw.setdefault("top_k", TOP_K)
    kw.setdefault("niter", NITER)
    if status:
        run.seen["status"] = str(status)
    return I.reduce_file(path, status=status, **kw)


def deltas(path) -> dict:
    """{module with its dots as underscores: change} as the soup (ComfyUI's loader) reads the file."""
    return {n.replace(".", "_"): S.delta_of(e) for n, e in S.read_ingredient(path).items()}


# ---------------------------------------------------------------- detection


@pytest.mark.parametrize("lowrank", [False, True])
def test_detection_equals_peft_and_the_change_is_the_untruncated_mitigation(lowrank):
    g = torch.Generator().manual_seed(3)
    for trial in range(4):
        W, _, _ = spectrum_weight(40, 32, 20 + trial)
        dW = (torch.randn(40, 3, generator=g) @ torch.randn(3, 32, generator=g)) * 0.8
        dW += 12.0 * unit(40, 30 + trial)[:, None] * unit(32, 40 + trial)[None]  # one planted direction
        seed = I.layer_seed(f"layer{trial}")
        before = torch.random.get_rng_state()
        idx, B, A = I.find_intruders(W, dW, top_k=4, threshold=0.9, lowrank=lowrank, niter=8, seed=seed)
        assert torch.equal(before, torch.random.get_rng_state())  # the pre-filter's seed does not leak out
        for lam in (0.75, 0.0):
            ref, ref_idx = peft_mitigated(W, dW, 4, 0.9, lam, lowrank, 8, seed)
            assert idx == ref_idx
            ours = W + I.reduced_change(dW, B, A, lam)
            assert torch.allclose(ours, ref, atol=1e-4, rtol=1e-4)
        if trial == 0:
            assert idx  # the planted direction (threshold 0.9 makes the random ones count too)


def test_a_planted_intruder_is_found_and_a_lora_aligned_with_the_base_has_none():
    W, U, V = spectrum_weight(OUT, IN, 5)
    planted = 14.0 * unit(OUT, 1)[:, None] * unit(IN, 2)[None]
    aligned = 0.5 * U[:, :1] @ V[:, :1].T
    for lowrank in (True, False):
        idx, B, A = I.find_intruders(W, planted, TOP_K, I.THRESHOLD, lowrank, NITER, seed=1)
        assert idx == [0]  # the strongest direction of the merged weight is the new one
        assert B.shape == (OUT, 1) and A.shape == (1, IN)
        # turning it all the way down (lambda 0) leaves the base's own directions standing
        assert torch.linalg.matrix_norm(W + I.reduced_change(planted, B, A, 0.0), 2) < 11.0
        assert I.find_intruders(W, aligned, TOP_K, I.THRESHOLD, lowrank, NITER, seed=1) == ([], None, None)


def test_top_k_larger_than_the_layer_is_clamped():
    W, _, _ = spectrum_weight(6, 5, 1)
    idx, _, _ = I.find_intruders(W, torch.zeros(6, 5), top_k=50, threshold=0.5, lowrank=True, niter=4)
    assert idx == []


# ---------------------------------------------------------------- the files


FORMATS = ("comfy", "peft", "folded", "comfy_ab", "kohya")


def layer_prefix(fmt, name):
    return {"peft": f"transformer.{name}.", "kohya": "lora_unet_" + name.replace(".", "_") + "."}.get(
        fmt, f"diffusion_model.{name}.")


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_round_trip_in_every_layout(run, fmt):
    spec = make_spec()
    src = write_lora(run.dir / "job_000100.safetensors", spec, fmt, meta={"ss_seed": "5"})
    rewrite_meta(src, rulztrainer_alpha="SENTINEL", rulztrainer_network="lora", ss_network_module="SENTINEL")
    assert lora.file_format(src) == fmt
    info = I.check_file(src)
    assert (info["format"], info["layers"], info["ranks"]) == (fmt, 3, [2, 3, 4])
    assert info["run_config"] == str(run.dir / "config.yaml")
    original = deltas(src)
    W = base_weights()
    rep = reduce(run, src, lambdas=(0.75, 0.5))
    assert rep["outs"] == [str(run.dir / "job_000100_intruders-l0.75-k3.safetensors"),
                           str(run.dir / "job_000100_intruders-l0.5-k3.safetensors")]
    assert (rep["layers"], rep["layers_with"], rep["directions"]) == (3, 1, 1)
    assert rep["per_layer"] == {NAMES[0]: 1} and rep["base"] == {"model": "fake-model", "quant": "auto"}
    state_in = load_file(str(src))
    for lam, out in zip((0.75, 0.5), rep["outs"]):
        assert lora.file_format(out) == fmt
        # the new change is exactly dW + (lambda - 1) B_I A_I of the same detection
        _, B, A = I.find_intruders(W[NAMES[0]], original[NAMES[0].replace(".", "_")], TOP_K, I.THRESHOLD, True, NITER,
                                   I.layer_seed(NAMES[0]))
        got = deltas(out)
        for n in NAMES:
            key = n.replace(".", "_")
            want = (I.reduced_change(original[key], B, A, lam) if n == NAMES[0] else original[key])
            assert torch.allclose(got[key], want, atol=1e-4, rtol=1e-4), (fmt, n)
        assert not torch.allclose(got[NAMES[0].replace(".", "_")], original[NAMES[0].replace(".", "_")], atol=1e-2)
        # per-module ranks: r + k for the layer with an intruder, the original elsewhere
        state = load_file(out)
        ranks = {n: next(v.shape[0] for k, v in state.items() if k.startswith(layer_prefix(fmt, n))
                         and k.endswith(("lora_down.weight", "lora_A.weight"))) for n in NAMES}
        assert ranks == {NAMES[0]: 5, NAMES[1]: 2, NAMES[2]: 3}
        # a layer without intruders is bit for bit as it was
        for n in NAMES[1:]:
            keys = [k for k in state_in if k.startswith(layer_prefix(fmt, n))]
            assert keys and all(torch.equal(state_in[k], state[k]) for k in keys), (fmt, n)
        # and the layer with one keeps its own factors side by side with the new rows
        q = layer_prefix(fmt, NAMES[0])
        down_key, up_key = (f"{q}lora_A.weight", f"{q}lora_B.weight") if fmt in ("peft", "folded", "comfy_ab") else (
            f"{q}lora_down.weight", f"{q}lora_up.weight")
        assert torch.equal(state[down_key][:4], state_in[down_key]) and torch.equal(state[up_key][:, :4],
                                                                                    state_in[up_key])
        if fmt in ("comfy", "kohya"):  # the scale stays: alpha = scale x the new rank
            assert float(state[f"{q}alpha"]) == pytest.approx(0.5 * 5)
            assert float(state_in[f"{q}alpha"]) == 2.0
        # metadata: the input's description stays, its layout keys are not copied, ours is added
        meta = lora.read_metadata(out)
        assert meta["ss_seed"] == "5"
        assert "SENTINEL" not in json.dumps(meta)
        rec = json.loads(meta["rulztrainer_intruders"])
        assert rec["source"] == src.name and rec["lambda"] == lam and rec["top_k"] == TOP_K
        assert rec["threshold"] == I.THRESHOLD and rec["lowrank"] is True and rec["niter"] == NITER
        assert rec["base"] == {"model": "fake-model", "quant": "auto"}
        assert (rec["layers"], rec["layers_with"], rec["directions"], rec["per_layer"]) == (3, 1, 1, {NAMES[0]: 1})
        if fmt == "peft":  # the PEFT config describes the new ranks
            cfg = lora.read_peft_metadata(out)
            assert cfg["r"] == 5 and cfg["rank_pattern"] == {NAMES[1]: 2, NAMES[2]: 3}
        if fmt == "folded":
            assert json.loads(meta[lora.FOLDED_ALPHA_KEY]) == {NAMES[0]: 5.0, NAMES[1]: 2.0, NAMES[2]: 3.0}


def test_bf16_files_stay_bf16_and_close(run):
    src = write_lora(run.dir / "a.safetensors", make_spec(), "comfy", dtype=torch.bfloat16)
    original = deltas(src)
    rep = reduce(run, src, lambdas=(0.5,))
    state = load_file(rep["outs"][0])
    assert all(v.dtype == torch.bfloat16 for k, v in state.items() if not k.endswith(".alpha"))
    _, B, A = I.find_intruders(base_weights()[NAMES[0]], original[NAMES[0].replace(".", "_")], TOP_K, I.THRESHOLD, True,
                               NITER, I.layer_seed(NAMES[0]))
    key = NAMES[0].replace(".", "_")
    want = I.reduced_change(original[key], B, A, 0.5)
    got = deltas(rep["outs"][0])[key]
    assert (got - want).norm() / want.norm() < 0.02


def test_an_unchanged_file_has_no_intruders_and_comes_out_identical(run):
    spec = make_spec()
    spec = {NAMES[1]: spec[NAMES[1]], NAMES[2]: spec[NAMES[2]]}
    src = write_lora(run.dir / "a.safetensors", spec, "comfy")
    rep = reduce(run, src)
    assert rep["layers_with"] == 0 and rep["directions"] == 0 and rep["per_layer"] == {}
    a, b = load_file(str(src)), load_file(rep["outs"][0])
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_a_peft_file_with_alpha_other_than_rank_is_refused(run):
    spec = make_spec()
    state = {}
    for n, (d, u, a) in spec.items():
        state[f"transformer.{n}.lora_A.weight"], state[f"transformer.{n}.lora_B.weight"] = d, u
    cfg = dict(lora.PEFT_CONFIG_TEMPLATE, r=4, lora_alpha=2.0, target_modules=list(spec),
               rank_pattern={NAMES[1]: 2, NAMES[2]: 3}, alpha_pattern={NAMES[1]: 2.0, NAMES[2]: 3.0})
    other = run.dir / "other.safetensors"
    save_file(state, str(other), metadata={"lora_adapter_metadata": json.dumps(
        {f"transformer.{k}": v for k, v in cfg.items()})})
    for call in (I.check_file, lambda p: reduce(run, p)):
        with pytest.raises(I.IntruderError, match=r"other\.safetensors.*alpha 2 for rank 4 on layers\.0\.attn\.q.*"
                                                  "different strengths"):
            call(other)
    assert run.seen["loads"] == 0
    # alpha equal to the rank everywhere (what this trainer writes, and a per-module pattern of it) passes
    cfg.update(lora_alpha=4.0, alpha_pattern={NAMES[1]: 2.0, NAMES[2]: 3.0})
    save_file(state, str(other), metadata={"lora_adapter_metadata": json.dumps(
        {f"transformer.{k}": v for k, v in cfg.items()})})
    assert I.check_file(other)["format"] == "peft"
    assert reduce(run, other)["layers_with"] == 1


def test_the_save_dtype_is_the_widest_so_no_layer_is_rounded_down(run):
    spec = make_spec()
    src = write_lora(run.dir / "m.safetensors", spec, "comfy", dtype=torch.bfloat16)
    state = load_file(str(src))
    k = f"diffusion_model.{NAMES[2]}.lora_up.weight"
    wide = torch.randn(state[k].shape, generator=torch.Generator().manual_seed(9)) * 0.01  # not a bf16 value
    state[k] = wide
    save_file(state, str(src), metadata=lora.read_metadata(src))
    rep = reduce(run, src, lambdas=(0.5,))
    out = load_file(rep["outs"][0])
    assert out[k].dtype == torch.float32 and torch.equal(out[k], wide)  # (bit for bit)
    assert all(v.dtype == torch.float32 for key, v in out.items() if not key.endswith(".alpha"))
    assert I._widest_dtype({"a": SimpleNamespace(down=torch.zeros(1, dtype=torch.bfloat16),
                                                 up=torch.zeros(1, dtype=torch.float16))}) == torch.float32


def test_an_output_that_appears_during_the_run_is_never_replaced(run, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    out = I.output_path(src, 0.75, TOP_K)
    real = lora.save_lora

    def racing(stubs, path, **kw):
        real(stubs, path, **kw)
        out.write_bytes(b"someone else")  # (made while this ran)

    monkeypatch.setattr(lora, "save_lora", racing)
    with pytest.raises(I.IntruderError, match=r"a_intruders-l0\.75-k3\.safetensors exists already"):
        reduce(run, src)
    assert out.read_bytes() == b"someone else"
    assert not list(run.dir.glob("*.part"))  # (the temporary file is gone)


def test_without_hard_links_the_output_is_still_published_but_not_over_a_file(run, monkeypatch):
    import os

    src = write_lora(run.dir / "a.safetensors", make_spec())

    def no_links(a, b):
        raise OSError("no hard links here")

    monkeypatch.setattr(os, "link", no_links)
    rep = reduce(run, src, lambdas=(0.75,))
    assert Path(rep["outs"][0]).is_file() and not list(run.dir.glob("*.part"))
    with pytest.raises(I._publish.__globals__["IntruderError"], match="exists already"):
        I._publish(run.dir / "x.part", Path(rep["outs"][0]), "a.safetensors")


def test_two_lambdas_with_one_output_name_are_refused_before_any_load(run):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    with pytest.raises(I.IntruderError, match=r"a\.safetensors.*same output name"):
        reduce(run, src, lambdas=(0.75, 0.7500001))
    assert run.seen["loads"] == 0 and not list(run.dir.glob("*_intruders*"))


def test_main_writes_a_check_refusal_to_the_status_file(run, capsys):
    dora = raw_file(run.dir / "d.safetensors", lora_keys({"diffusion_model.a.dora_scale": (1, 4)}))
    status = run.dir / "s.json"
    assert I.main([str(dora), "--status", str(status)]) == 2
    data = json.loads(status.read_text(encoding="utf-8"))
    assert data["state"] == "failed" and "d.safetensors" in data["error"] and "DoRA" in data["error"]
    assert "DoRA" in capsys.readouterr().err


# ---------------------------------------------------------------- the kohya mapping


def sdxl_like():
    root = nn.Module()
    for name in ("unet.down.0.attn.to_q", "unet.down.0.attn.to_k", "unet.mid.ff", "te.layers.0.proj"):
        parent = root
        *path, leaf = name.split(".")
        for p in path:
            if p not in parent._modules:
                parent.add_module(p, nn.Module())
            parent = parent._modules[p]
        parent.add_module(leaf, nn.Linear(8, 8, bias=False))
    return root


def anima_like():
    root = nn.Module()
    root.add_module("blocks", nn.ModuleList([nn.Module(), nn.Module()]))
    for blk in root.blocks:
        blk.add_module("self_attn", nn.Module())
        blk.self_attn.add_module("q_proj", nn.Linear(8, 8, bias=False))
        blk.add_module("mlp_in", nn.Linear(8, 8, bias=False))
    return root


@pytest.mark.parametrize("make, trained", [
    (sdxl_like, ["unet.down.0.attn.to_q", "unet.down.0.attn.to_k", "unet.mid.ff"]),
    (anima_like, ["blocks.0.self_attn.q_proj", "blocks.1.self_attn.q_proj", "blocks.1.mlp_in"])])
def test_the_kohya_mapping_agrees_with_load_lora_weights(tmp_path, make, trained):
    model = make()
    injected = lora.inject_lora(model, 2, 2.0, [], names=trained)
    path = tmp_path / "k.safetensors"
    lora.save_lora(injected, path, dtype=torch.float32, fmt="kohya")
    assert lora.file_format(path) == "kohya"
    fresh = make()  # (the model as this tool gets it: no LoRA modules)
    mapping = I.kohya_map(n for n, _ in I._linear_modules(fresh).items())
    stems = {k.removeprefix("lora_unet_")[: -len(".lora_down.weight")] for k in load_file(str(path))
             if k.endswith(".lora_down.weight")}
    assert {mapping[s][0] for s in stems} == set(trained) and all(len(mapping[s]) == 1 for s in stems)
    assert lora.load_lora_weights(lora.inject_lora(make(), 2, 2.0, [], names=trained), path) == len(trained)
    if make is sdxl_like:  # the text encoder's layers have no kohya name here
        assert not any("te_" in k for k in mapping)


def test_an_ambiguous_kohya_name_is_refused_only_when_the_file_uses_it():
    mapping_names = {"a.b_c": nn.Linear(2, 2), "a_b.c": nn.Linear(2, 2), "x.y": nn.Linear(2, 2)}
    d, u = torch.zeros(1, 2), torch.zeros(2, 1)
    layer = lambda n: {n: I._Layer(n, d, u, 1.0, 1.0)}  # noqa: E731
    I._resolve_modules("f.safetensors", layer("x_y"), "kohya", mapping_names)
    with pytest.raises(I.IntruderError, match="f.safetensors.*ambiguous"):
        I._resolve_modules("f.safetensors", layer("a_b_c"), "kohya", mapping_names)
    with pytest.raises(I.IntruderError, match="not in the base model"):
        I._resolve_modules("f.safetensors", layer("nothing_here"), "kohya", mapping_names)


# ---------------------------------------------------------------- refusals


def raw_file(path, tensors, meta=None):
    save_file({k: torch.zeros(*s) for k, s in tensors.items()}, str(path), metadata=meta or {"format": "pt"})
    return path


def lora_keys(extra):
    keys = {"diffusion_model.a.lora_down.weight": (2, 4), "diffusion_model.a.lora_up.weight": (4, 2)}
    keys.update(extra)
    return keys


@pytest.mark.parametrize("extra, why", [
    ({"diffusion_model.a.dora_scale": (1, 4)}, "DoRA"),
    ({"diffusion_model.b.lokr_w1": (2, 2), "diffusion_model.b.lokr_w2": (2, 2)}, "LoKr"),
    ({"diffusion_model.b.oft_blocks": (2, 2, 2)}, "OFT"),
    ({"diffusion_model.b.boft_blocks": (2, 2, 2)}, "BOFT"),
    ({"diffusion_model.b.hada_w1_a": (2, 2)}, "LoHa"),
    ({"diffusion_model.b.a1.weight": (2, 2)}, "GLoRA"),
    ({"diffusion_model.b.diff": (2, 2)}, "diff"),
    ({"diffusion_model.b.weight": (2, 2)}, "not LoRA factors"),
    ({"diffusion_model.b.lora_down.weight": (2, 4)}, "no complete"),
    ({"lora_te_b.lora_down.weight": (2, 4), "lora_te_b.lora_up.weight": (4, 2)}, "does not start with"),
])
def test_what_is_not_a_plain_lora_is_refused(tmp_path, extra, why):
    path = raw_file(tmp_path / "x.safetensors", lora_keys(extra))
    with pytest.raises(I.IntruderError, match=rf"x\.safetensors.*{why}"):
        I.check_file(path)


def test_dora_and_lokr_metadata_alone_refuses_and_other_refusals(tmp_path, run, monkeypatch):
    plain = raw_file(tmp_path / "d.safetensors", lora_keys({}), {"rulztrainer_dora": "input axis"})
    with pytest.raises(I.IntruderError, match=r"d\.safetensors.*DoRA"):
        I.check_file(plain)
    plain = raw_file(tmp_path / "l.safetensors", lora_keys({}), {"rulztrainer_network": "lokr"})
    with pytest.raises(I.IntruderError, match=r"l\.safetensors.*LoKr"):
        I.check_file(plain)
    with pytest.raises(I.IntruderError, match="not a file"):
        I.check_file(tmp_path / "missing.safetensors")
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not safetensors")
    with pytest.raises(I.IntruderError, match=r"junk\.safetensors.*not a readable"):
        I.check_file(junk)
    expert = raw_file(tmp_path / "job_high_noise.safetensors", lora_keys({}))
    with pytest.raises(I.IntruderError, match=r"job_high_noise\.safetensors.*Wan 2\.2 A14B"):
        I.check_file(expert)
    # a run config that trains the A14B pair refuses its files too
    folder = tmp_path / "wan"
    folder.mkdir()
    (folder / "config.yaml").write_text("job_name: w\nmodel_arch: wan22_14b\n", encoding="utf-8")
    wan = raw_file(folder / "w.safetensors", lora_keys({}))
    with pytest.raises(I.IntruderError, match=r"w\.safetensors.*Wan 2\.2 A14B"):
        I.check_file(wan)


def test_plain_loras_from_other_sessions_with_a_trained_as_key_are_accepted(run):
    src = write_lora(run.dir / "a.safetensors", make_spec(), "comfy", meta={"rulztrainer_trained_as": "hra"})
    assert I.check_file(src)["layers"] == 3
    rep = reduce(run, src)
    assert json.loads(lora.read_metadata(rep["outs"][0])["rulztrainer_intruders"])["layers_with"] == 1
    # dropped from the output, as from a soup or a post-hoc EMA (the shared converted-file contract: the key is in
    # lora.FORMAT_META_KEYS): the reduced change is no longer what that adapter trained
    assert "rulztrainer_trained_as" not in lora.read_metadata(rep["outs"][0])


@pytest.mark.parametrize("lam", [1.0, -0.1, 1.5])
def test_lambda_must_be_at_least_0_and_below_1(run, lam):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    with pytest.raises(I.IntruderError, match="lambda"):
        reduce(run, src, lambdas=(0.5, lam))
    assert run.seen["loads"] == 0 and not list(run.dir.glob("*_intruders*"))


def test_a_missing_run_config_needs_config(run):
    folder = run.dir / "loose"
    folder.mkdir()
    src = write_lora(folder / "a.safetensors", make_spec())
    assert I.check_file(src)["run_config"] is None
    with pytest.raises(I.IntruderError, match=r"a\.safetensors.*--config"):
        reduce(run, src)
    assert run.seen["loads"] == 0
    rep = reduce(run, src, config=run.dir / "config.yaml")  # a config given by hand works
    assert rep["layers_with"] == 1


def test_outputs_are_never_overwritten_and_it_is_refused_before_any_model_load(run):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    first = reduce(run, src, lambdas=(0.75,))
    out = Path(first["outs"][0])
    before = out.read_bytes()
    run.seen["loads"] = 0
    with pytest.raises(I.IntruderError, match=r"a_intruders-l0\.75-k3\.safetensors exists"):
        reduce(run, src, lambdas=(0.5, 0.75))  # (one of the two exists: neither is written)
    assert run.seen["loads"] == 0 and out.read_bytes() == before
    assert not (run.dir / "a_intruders-l0.5-k3.safetensors").exists()


def test_two_lambdas_from_one_detection_make_two_files(run):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    rep = reduce(run, src, lambdas=(0.75, 0.5))
    assert run.seen["loads"] == 1 and [Path(o).name for o in rep["outs"]] == [
        "a_intruders-l0.75-k3.safetensors", "a_intruders-l0.5-k3.safetensors"]
    k = NAMES[0].replace(".", "_")
    d75, d50 = deltas(rep["outs"][0])[k], deltas(rep["outs"][1])[k]
    assert (d75 - d50).norm() > 0.1 and rep["lambdas"] == [0.75, 0.5]


def test_the_wrong_base_model_is_refused_with_the_file_named(run, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    monkeypatch.setattr(I, "load_base_model", lambda cfg, quant=None, log_fn=None: (
        fake_model({"other.layer": torch.zeros(4, 4)}), {"model": "m", "quant": "auto"}))
    with pytest.raises(I.IntruderError, match=r"a\.safetensors.*not in the base model"):
        reduce(run, src)
    assert not list(run.dir.glob("*_intruders*"))


# ---------------------------------------------------------------- names, status, command line


def test_output_names_and_their_checkpoint_kind(tmp_path):
    src = tmp_path / "job_000200.safetensors"
    assert I.output_path(src, 0.75).name == "job_000200_intruders-l0.75.safetensors"
    assert I.output_path(src, 0.5).name == "job_000200_intruders-l0.5.safetensors"
    assert I.output_path(src, 0.5, 20, 0.4).name == "job_000200_intruders-l0.5-k20-t0.4.safetensors"
    assert I.output_path(src, 0.5, I.TOP_K, 0.3).name.endswith("-l0.5-t0.3.safetensors")
    for source in ("job_000200", "job_best", "job", "job_best_face", "job_000200_r16"):
        for lam in (0.75, 0.5, 0):
            for args in ((), (20, 0.4)):
                name = I.output_path(tmp_path / f"{source}.safetensors", lam, *args).name
                assert ckptnames.parse(name).kind == "other", name  # never a step, never a "best"
                assert ckptnames.parse(name, "job").kind == "other", name
                assert ckptnames.parse(name, "job").step is None
    folder = tmp_path / "out"
    folder.mkdir()
    for n in ("job_000200.safetensors", I.output_path(src, 0.75).name, I.output_path(src, 0.5).name):
        (folder / n).write_bytes(b"x")
    assert set(ckptnames.step_checkpoints(folder, "job")) == {200}
    assert len(ckptnames.step_checkpoints(folder, "job")[200]) == 1  # the outputs are not part of that checkpoint


def test_the_status_file_goes_through_its_states_to_done(run):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    status = run.dir / "status.json"
    rep = reduce(run, src, status=status)
    assert run.seen["state"] == "loading"  # (what the file said when the model loaded)
    data = json.loads(status.read_text(encoding="utf-8"))
    assert data["state"] == "done" and data["error"] is None
    assert (data["layer"], data["layers"], data["directions"]) == (3, 3, 1)
    assert data["outs"] == rep["outs"] and data["eta_s"] == 0.0 and data["report"]["per_layer"] == rep["per_layer"]
    assert set(data) == {"state", "layer", "layers", "current", "directions", "eta_s", "outs", "error", "report"}
    assert set(rep) == {"source", "outs", "layers", "layers_with", "directions", "per_layer", "seconds", "device",
                        "base", "lambdas", "top_k", "threshold", "lowrank", "niter"}
    assert rep["device"] == "cpu" and rep["seconds"] > 0


def test_a_failed_run_says_why_in_the_status_and_raises(run, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    status = run.dir / "status.json"

    def boom(cfg, quant=None, log_fn=None):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(I, "load_base_model", boom)
    with pytest.raises(RuntimeError):
        reduce(run, src, status=status)
    data = json.loads(status.read_text(encoding="utf-8"))
    assert data["state"] == "failed" and "out of memory" in data["error"] and "report" not in data
    refused = run.dir / "refused.json"
    with pytest.raises(I.IntruderError):
        reduce(run, src, status=refused, lambdas=(1.0,))
    assert json.loads(refused.read_text(encoding="utf-8"))["state"] == "failed"


def test_the_progress_has_an_eta_from_the_mean_time_per_layer(run, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    written = []
    real = I._Status.update

    def spy(self, force=False, **fields):
        real(self, force=True, **fields)  # (every update is written)
        if self.data["state"] == "running" and "eta_s" in fields:
            written.append((self.data["layer"], self.data["eta_s"]))

    monkeypatch.setattr(I._Status, "update", spy)
    ticks = iter(range(100))  # a clock that moves 1 s per reading: CI's fast runner read a tiny layer as 0 s
    monkeypatch.setattr(I, "_clock", lambda: float(next(ticks)))
    reduce(run, src, status=run.dir / "s.json")
    assert [layer for layer, _ in written] == [1, 2, 3] and written[-1][1] == 0.0
    # mean time so far x layers left: started at 0, layer 1 read at 1 (2 left), layer 2 at 2 (1 left)
    assert [eta for _, eta in written] == [2.0, 1.0, 0.0]


def test_main_exit_codes(run, capsys, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    assert I.main([str(src), "--lambda", "0.75", "0.5", "--top-k", str(TOP_K), "--niter", str(NITER),
                   "--status", str(run.dir / "s.json")]) == 0
    out = capsys.readouterr().out
    assert "1 intruder directions in 1 of 3 layers" in out and "layers.0.attn.q 1" in out
    assert "a_intruders-l0.75-k3.safetensors" in out and "a_intruders-l0.5-k3.safetensors" in out
    assert json.loads((run.dir / "s.json").read_text(encoding="utf-8"))["state"] == "done"
    assert I.main([str(src), "--top-k", str(TOP_K)]) == 2  # the output exists
    assert "a_intruders-l0.75-k3.safetensors exists" in capsys.readouterr().err
    assert I.main([str(src), "--lambda", "1.0"]) == 2
    assert I.main([str(run.dir / "nope.safetensors")]) == 2
    capsys.readouterr()
    other = write_lora(run.dir / "b.safetensors", make_spec())
    monkeypatch.setattr(I, "load_base_model", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert I.main([str(other)]) == 1


def test_options_reach_the_job(run, monkeypatch):
    src = write_lora(run.dir / "a.safetensors", make_spec())
    seen = {}

    def fake_find(W, dW, top_k, threshold, lowrank, niter, seed, device):
        seen.update(top_k=top_k, threshold=threshold, lowrank=lowrank, niter=niter, device=device)
        return [], None, None

    monkeypatch.setattr(I, "find_intruders", fake_find)
    rep = I.reduce_file(src, top_k=7, threshold=0.4, lowrank=False, niter=11, device="cpu")
    assert seen == {"top_k": 7, "threshold": 0.4, "lowrank": False, "niter": 11, "device": "cpu"}
    assert Path(rep["outs"][0]).name == "a_intruders-l0.75-k7-t0.4.safetensors"
    assert re.search(r"-k7-t0\.4", rep["outs"][0])


def test_the_lora_tester_loads_an_intruder_reduced_kohya_file_exactly(run, tmp_path):
    """A kohya output (SDXL, Anima) with intruders found has rank r + k on those layers. The tester loads kohya files
    with LocalRunner.use's file route: slots made at the run's rank, lora.fit_ranks_to_file (each layer to the file's
    rank and alpha, since EVA), then lora.load_lora_weights. Through that route every layer's change is the one
    ComfyUI's loader reads from the file, and validate lets the file into a test."""
    import test_loratest as TL  # the tester's own spec helpers (tests/ is on sys.path under pytest)

    from rulztrainer import loratest as T

    src = write_lora(run.dir / "job_000100.safetensors", make_spec(), "kohya")
    out = Path(reduce(run, src, lambdas=(0.75,))["outs"][0])
    assert lora.file_format(out) == "kohya" and json.loads(lora.read_metadata(out)["rulztrainer_intruders"])[
        "directions"] == 1
    inj = lora.inject_lora(fake_model(base_weights()), 4, 4.0, [], names=NAMES)  # the run's rank, as the Renderer makes
    assert lora.fit_ranks_to_file(inj, out) == 3  # q 5, k 2, up 3: none of them is the run's 4
    assert lora.load_lora_weights(inj, out) == len(NAMES)
    want = deltas(out)
    for n in NAMES:
        assert torch.allclose(inj[n].delta_weight().float(), want[n.replace(".", "_")], atol=1e-5), n
    assert inj[NAMES[0]].rank == 5
    # and the tester's spec check lets such a file in
    spec = TL.make_spec(tmp_path)
    path = tmp_path / spec["contestants"][0]["lora"]
    TL.kohya_file(path, ["unet.a.q"])
    save_file(load_file(str(path)), str(path),
              metadata={"rulztrainer_intruders": json.dumps({"directions": 3, "lambda": 0.75})})
    T.validate(spec, tmp_path)
