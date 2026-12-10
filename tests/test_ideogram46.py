"""Ideogram 4.6 support without model weights: the ported transformer (with and without reference pictures) against
Ideogram's own modeling_ideogram4_6.py (vendored in tests/reference/ideogram46, tiny random weights, fp32), the 12-step
CFG-free sampling loop and its schedule against Ideogram's scheduler.py and pipeline loop, the training noise levels,
the latent table, diffusers-trainer LoRAs with per-part alphas, detection and refusals both ways, the config tables,
captions and the empty prompt, and that nothing here runs under autocast."""
import copy
import importlib
import importlib.util
import json
import logging
import math
import re
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs, capabilities, comfy_files, config, remoterender, runplan  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.ideogram4 import loading as IL  # noqa: E402
from rulztrainer.ideogram4 import prompts as P  # noqa: E402
from rulztrainer.ideogram4 import sampler as S4  # noqa: E402
from rulztrainer.ideogram4 import sampler46 as S46  # noqa: E402
from rulztrainer.ideogram4 import single_file as ISF  # noqa: E402
from rulztrainer.ideogram4.model import Ideogram4Transformer, reference_position_ids  # noqa: E402

IDEO4 = archs.arch_by_name("ideogram4")
IDEO46 = archs.arch_by_name("ideogram46")
REF_DIR = Path(__file__).resolve().parent / "reference" / "ideogram46"
TINY = dict(in_channels=16, num_layers=2, attention_head_dim=64, num_attention_heads=2, intermediate_size=96,
            adaln_dim=32, llm_features_dim=40, rope_theta=5_000_000, mrope_section=(6, 5, 5), norm_eps=1e-5)
REF_CH = 24  # a tiny reference-token width (the release's is 512)
TINY46 = {**TINY, "ref_in_channels": REF_CH}


# ---------------------------------------------------------------- Ideogram's reference code


def _load_reference():
    name = "ideogram46_ref"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REF_DIR / "__init__.py",
                                                      submodule_search_locations=[str(REF_DIR)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return (importlib.import_module(f"{name}.modeling_ideogram4_6"), importlib.import_module(f"{name}.scheduler"),
            importlib.import_module(f"{name}.constants"), importlib.import_module(f"{name}.latent_norm"))


MODELING, SCHED, CONST, LATENT_NORM = _load_reference()


def ref_model(seed=0):
    """Ideogram's transformer with random weights under which attention, text, references and positions all matter."""
    torch.manual_seed(seed)
    cfg = MODELING.Ideogram4_6Config(emb_dim=128, num_layers=2, num_heads=2, intermediate_size=96, adanln_dim=32,
                                     in_channels=16, ref_in_channels=REF_CH, llm_features_dim=40,
                                     mrope_section=(6, 5, 5))
    ref = MODELING.Ideogram4_6Transformer(cfg).float().eval()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            if n.endswith(("norm1.weight", "norm2.weight", "norm_q.weight", "norm_k.weight", "llm_cond_norm.weight")):
                p.normal_(1.0, 0.2)
            else:
                p.normal_(0, 0.5 if "adaln_modulation" in n else 0.05)
    return ref


def pair(seed=0):
    ref = ref_model(seed)
    ours = Ideogram4Transformer(**TINY46).float().eval()
    missing, unexpected = ours.load_state_dict({k: v.clone() for k, v in ref.state_dict().items()}, strict=True)
    assert not missing and not unexpected
    return ours, ref


def ref_positions(grids, start):
    """A literal transcription of Ideogram4_6Pipeline._reference_position_ids."""
    blocks, next_start = [], 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start


def ref_forward(ref, x, model_time, feats, refs=()):
    """Ideogram's forward on the pipeline's packed layout for one sample: [text][reference tokens][image tokens], no
    padding, segment id 1. x [1, C, h, w], model_time the model's t (0 noise, 1 clean), feats [n, D], refs a list of
    (tokens [R_i, REF_CH], (rows, columns)). Returns the image tokens' output [1, C, h, w] (clean - noise)."""
    c, h, w = x.shape[1:]
    n_text = feats.shape[0]
    ref_tok = torch.cat([t for t, _ in refs]) if refs else torch.zeros(0, REF_CH)
    cond = n_text + ref_tok.shape[0]
    total = cond + h * w
    pos = torch.zeros(1, total, 3, dtype=torch.long)
    ind = torch.full((1, total), CONST.SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    seg = torch.full((1, total), CONST.SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
    text_pos = torch.arange(n_text)
    pos[0, :n_text] = torch.stack([text_pos] * 3, dim=1)
    ind[0, :n_text] = CONST.LLM_TOKEN_INDICATOR
    if refs:
        pos[0, n_text:cond] = ref_positions([g for _, g in refs], n_text)
        ind[0, n_text:cond] = CONST.INPUT_IMAGE_LATENT_INDICATOR
    h_idx = torch.arange(h).view(-1, 1).expand(h, w).reshape(-1)
    w_idx = torch.arange(w).view(1, -1).expand(h, w).reshape(-1)
    pos[0, cond:] = torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + CONST.IMAGE_POSITION_OFFSET
    ind[0, cond:] = CONST.OUTPUT_IMAGE_INDICATOR
    seg[0] = 1
    llm = torch.zeros(1, total, feats.shape[-1])
    llm[0, :n_text] = feats
    xin = torch.zeros(1, total, c)
    xin[0, cond:] = x[0].flatten(1).T
    refl = torch.zeros(1, total, REF_CH)
    refl[0, n_text:cond] = ref_tok
    out = ref(llm_features=llm, x=xin, ref_latents=refl, t=torch.full((1,), float(model_time)), position_ids=pos,
              segment_ids=seg, indicator=ind)
    return out[:, cond:].transpose(1, 2).reshape(1, c, h, w)


def mtime(timestep):
    """The model time the port computes from a timestep (sigma * 1000), in float32 as it does."""
    return float(1.0 - torch.tensor(timestep, dtype=torch.float32) / 1000.0)


def ref_tokens(*grids, seed=5):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randn(gh * gw, REF_CH, generator=gen), (gh, gw)) for gh, gw in grids]


def port_refs(refs):
    return torch.cat([t for t, _ in refs])[None], [g for _, g in refs]


# ---------------------------------------------------------------- the model against Ideogram's


def test_port_matches_ideogram_without_references_padded_and_alone():
    ours, ref = pair()
    x = torch.randn(2, 16, 3, 5)
    sigma = torch.tensor([0.7, 0.25])
    lens = (9, 4)
    enc = torch.randn(2, max(lens), 40)
    mask = torch.zeros(2, max(lens), dtype=torch.bool)
    for i, n in enumerate(lens):
        mask[i, :n] = True
        enc[i, n:] = 0.0
    with torch.no_grad():
        got = ours(x, sigma * 1000.0, enc, mask)
        for i, n in enumerate(lens):
            want = -ref_forward(ref, x[i:i + 1], mtime(float(sigma[i] * 1000.0)), enc[i, :n])
            assert torch.allclose(got[i:i + 1], want, atol=1e-5, rtol=1e-4), (got[i:i + 1] - want).abs().max()
        # the comparison is sensitive: other text moves the output far more than the tolerance
        assert (ours(x, sigma * 1000.0, torch.randn_like(enc) * mask[..., None], mask) - got).abs().mean() > 0.05


def test_port_matches_ideogram_with_one_reference():
    ours, ref = pair(1)
    x = torch.randn(1, 16, 3, 4)
    enc = torch.randn(1, 7, 40)
    refs = ref_tokens((2, 3))
    toks, grids = port_refs(refs)
    with torch.no_grad():
        got = ours(x, torch.tensor([420.0]), enc, None, ref_tokens=toks, ref_grids=grids)
        want = -ref_forward(ref, x, mtime(420.0), enc[0], refs)
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-4), (got - want).abs().max()
        # the reference matters: without it, or with other tokens, the output moves
        assert (ours(x, torch.tensor([420.0]), enc, None) - got).abs().mean() > 0.01
        other, _ = port_refs(ref_tokens((2, 3), seed=9))
        assert (ours(x, torch.tensor([420.0]), enc, None, ref_tokens=other, ref_grids=grids) - got).abs().mean() > 0.01


def test_port_matches_ideogram_with_two_references_and_padded_text():
    ours, ref = pair(2)
    x = torch.randn(1, 16, 4, 3)
    enc = torch.randn(1, 9, 40)
    mask = torch.zeros(1, 9, dtype=torch.bool)
    mask[0, :6] = True  # six real tokens, three of padding: the references start at 6
    enc[0, 6:] = 0.0
    refs = ref_tokens((2, 2), (1, 3), seed=11)
    toks, grids = port_refs(refs)
    with torch.no_grad():
        got = ours(x, torch.tensor([300.0]), enc, mask, ref_tokens=toks, ref_grids=grids)
        want = -ref_forward(ref, x, mtime(300.0), enc[0, :6], refs)
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-4), (got - want).abs().max()


def test_reference_positions_are_ideograms():
    for grids, start in (([(2, 3)], 5), ([(2, 2), (1, 3), (4, 1)], 11), ([(3, 3)], 0)):
        assert torch.equal(reference_position_ids(grids, start), ref_positions(grids, start))


def test_no_reference_run_with_a_zero_row_equals_an_ideogram4_model():
    """4.6's row 0 of the reference indicator is added to every token even with no reference: with that row zero, a 4.6
    model is exactly an Ideogram 4 model of the same other weights (and an Ideogram 4 model is bitwise itself)."""
    ours46, _ = pair(3)
    ours4 = Ideogram4Transformer(**TINY).float().eval()
    state = {k: v for k, v in ours46.state_dict().items() if "ref_latent_proj" not in k and "reference_latent" not in k}
    ours4.load_state_dict(state, strict=True)
    with torch.no_grad():
        ours46.reference_latent_indicator.weight[0].zero_()
        x, enc = torch.randn(1, 16, 3, 3), torch.randn(1, 5, 40)
        a, b = ours46(x, 500.0, enc, None), ours4(x, 500.0, enc, None)
        assert torch.equal(a, b)
        assert "ref_in_channels" not in ours4.config and ours46.config["ref_in_channels"] == REF_CH
        ours46.reference_latent_indicator.weight[0].fill_(0.3)  # and row 0 matters, as in Ideogram's forward
        assert (ours46(x, 500.0, enc, None) - b).abs().mean() > 1e-3


def test_references_refuse_what_they_cannot_do():
    ours, _ = pair(4)
    x, enc = torch.randn(1, 16, 3, 3), torch.randn(1, 4, 40)
    toks, grids = port_refs(ref_tokens((2, 2)))
    with pytest.raises(ValueError, match="batch size 1"):
        ours(torch.randn(2, 16, 3, 3), 500.0, torch.randn(2, 4, 40), None, ref_tokens=toks.expand(2, -1, -1),
             ref_grids=grids)
    with pytest.raises(ValueError, match="token_keep"):
        ours(x, 500.0, enc, None, token_keep=torch.arange(4), ref_tokens=toks, ref_grids=grids)
    with pytest.raises(ValueError, match="ref_grids"):
        ours(x, 500.0, enc, None, ref_tokens=toks, ref_grids=[(1, 1)])
    ours4 = Ideogram4Transformer(**TINY).eval()
    with pytest.raises(ValueError, match="Ideogram 4.6"):
        ours4(x, 500.0, enc, None, ref_tokens=toks, ref_grids=grids)


def test_no_autocast_in_the_training_or_sampling_path():
    ours, _ = pair(6)
    x, enc = torch.randn(1, 16, 3, 3), torch.randn(1, 4, 40)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="autocast"):
            ours(x, 500.0, enc, None)
    ours(x, 500.0, enc, None)  # the same call outside it runs
    # Ideogram 4's forward is not changed by this
    ours4 = Ideogram4Transformer(**TINY).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ours4(x, 500.0, enc, None)
    # and no module of the trainer opens an autocast context: a 4.6 run cannot be in one
    root = Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(root)) for p in (root / "rulztrainer").rglob("*.py")
                 if re.search(r"\bautocast\(", p.read_text(encoding="utf-8"))]
    assert offenders == []


# ---------------------------------------------------------------- sampling


def _ref_loop(ref, noise, feats, height, width, steps, neg=None, cfg=1.0, mu=1.25, std=2.25, alpha=0.25):
    """The pipeline's loop (Ideogram4_6Pipeline.__call__) on one sample, latents in [1, C, h, w]."""
    schedule = SCHED.get_schedule_for_resolution((height, width), known_mean=mu, std=std, alpha=alpha)
    intervals = SCHED.make_step_intervals(steps)
    z = noise.clone()
    for i in range(steps - 1, -1, -1):
        t_val = float(schedule(intervals[i + 1].unsqueeze(0)).item())
        s_val = float(schedule(intervals[i].unsqueeze(0)).item())
        v = ref_forward(ref, z, t_val, feats)
        if neg is not None:
            u = ref_forward(ref, z, t_val, neg)
            v = u + cfg * (v - u)
        z = z + v * (s_val - t_val)
    return z


@pytest.mark.parametrize("steps, guided", [(12, False), (5, True)])
def test_sampling_loop_matches_ideograms_pipeline(steps, guided):
    ours, ref = pair(7)
    h, w = 4, 5
    noise = torch.randn(1, 16, h, w, generator=torch.Generator().manual_seed(3))
    enc = torch.randn(1, 6, 40)
    neg = torch.randn(1, 3, 40)
    m6, m3 = torch.ones(1, 6, dtype=torch.bool), torch.ones(1, 3, dtype=torch.bool)
    got = S46.sample(ours, enc, m6, neg, m3, width=16 * w, height=16 * h, steps=steps, cfg=2.0 if guided else 1.0,
                     seed=0, device="cpu", noise=noise)
    want = _ref_loop(ref, noise, enc[0], 16 * h, 16 * w, steps, neg=neg[0] if guided else None,
                     cfg=2.0 if guided else 1.0)
    assert torch.allclose(got, want, atol=2e-4, rtol=1e-4), (got - want).abs().max()
    # cfg 1 runs one pass per step: the negative is never read
    if not guided:
        again = S46.sample(ours, enc, m6, None, None, width=16 * w, height=16 * h, steps=steps, cfg=1.0, seed=0,
                           device="cpu", noise=noise)
        assert torch.equal(again, got)


def test_schedule_is_ideograms_v4_6_turbo_12():
    assert (S46.STEPS, S46.MU, S46.STD, S46.ALPHA) == (12, 1.25, 2.25, 0.25)
    for steps, (h, w) in ((12, (1024, 1024)), (12, (768, 1344)), (8, (512, 512)), (30, (2048, 2048))):
        sch = SCHED.get_schedule_for_resolution((h, w), known_mean=1.25, std=2.25, alpha=0.25)
        want = sch(SCHED.make_step_intervals(steps))
        assert torch.equal(S46.model_times(steps, h, w), want)
        sig = S46.ideogram46_sigmas(steps, h, w)
        assert sig.dtype == torch.float32 and len(sig) == steps + 1 and bool((sig[1:] < sig[:-1]).all())
        assert torch.allclose(sig.double(), (1 - want.double()).flip(0), atol=1e-7)
        # Ideogram's schedule ends at its clamp (sigma 0.00055), it is not forced to 0 as Ideogram 4's sampler does
        assert 0.0 < float(sig[-1]) < 1e-3 and abs(float(sig[-1]) - 1 / (1 + math.exp(7.5))) < 1e-6
        assert 0.999 < float(sig[0]) < 1.0
    assert S46.resolution_mean(1024, 1024) == pytest.approx(1.25 + 0.25 * math.log(4))
    # the arch hands the same numbers to the trainer
    assert torch.equal(IDEO46.sample_sigmas(None, 12, 1024, 1024, 5.0), S46.ideogram46_sigmas(12, 1024, 1024))
    assert (IDEO46.default_sample_steps, IDEO46.default_sample_cfg) == (12, 1.0)
    assert float(IDEO4.sample_sigmas(None, 12, 1024, 1024, 5.0)[-1]) == 0.0  # Ideogram 4 unchanged


def test_training_noise_levels_follow_diffusers_official_trainer():
    n = 40000
    for tokens, mean in ((1024, 1.0), (4096, 1.0 + 0.5 * math.log(4)), (2304, 1.0 + 0.5 * math.log(2.25))):
        # tokens are 16 px cells: 1024 = 512 x 512, 4096 = 1 MP side 1024, 2304 = 768 x 768
        assert IDEO46.resolution_mu(tokens) == pytest.approx(mean)
        r = IDEO46.reference_sigmas(n, torch.Generator().manual_seed(0), tokens)
        assert 0.0 < float(r.min()) and float(r.max()) < 1.0
        z = torch.logit(r.double())
        assert abs(float(z.mean()) - mean) < 0.03 and abs(float(z.std()) - 1.0) < 0.03
    # Ideogram 4's distribution is its own (mean 0.5 + 0.5 ln, unchanged)
    r4 = IDEO4.reference_sigmas(n, torch.Generator().manual_seed(0), 1024)
    assert abs(float(torch.logit(r4.double()).mean()) - 0.5) < 0.03
    from rulztrainer.trainer import sample_sigmas

    s = sample_sigmas(TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", timestep_sampling="reference"), 64,
                      torch.Generator().manual_seed(1), tokens=1024)
    assert s.shape == (64,) and 0 < float(s.min()) and float(s.max()) < 1


def test_latent_table_is_the_trainers_so_the_cache_tag_is_shared():
    shift, scale = LATENT_NORM.get_latent_norm()
    assert shift.shape == scale.shape == (128,)
    assert torch.equal(torch.tensor(IL.LATENT_SHIFT, dtype=torch.float32), shift.to(torch.float32))
    assert torch.equal(torch.tensor(IL.LATENT_SCALE, dtype=torch.float32), scale.to(torch.float32))
    assert IDEO46.latent_tag == IDEO4.latent_tag == "_ideo4"


# ---------------------------------------------------------------- LoRA layouts


def _split_lora(tmp_path, name, alphas=None, pattern=None, rank=2, layer=1, uniform=None):
    """A LoRA file in the official diffusers trainer's layout (split to_q / to_k / to_v, to_out.0, lora_A / lora_B), with
    per-part alphas as `.alpha` tensors (alphas), as PEFT's alpha_pattern (pattern) or one lora_alpha (uniform)."""
    gen = torch.Generator().manual_seed(21)
    state, parts = {}, {}
    for n in ("to_q", "to_k", "to_v", "to_out.0"):
        a, b = torch.randn(rank, 128, generator=gen) * 0.1, torch.randn(128, rank, generator=gen) * 0.1
        parts[n] = (a, b)
        state[f"transformer.layers.{layer}.attention.{n}.lora_A.weight"] = a
        state[f"transformer.layers.{layer}.attention.{n}.lora_B.weight"] = b
        if alphas:
            state[f"transformer.layers.{layer}.attention.{n}.alpha"] = torch.tensor(float(alphas[n]))
    meta = {}
    if pattern or uniform:
        cfg = {"transformer.r": rank, "transformer.lora_alpha": float(uniform or rank)}
        if pattern:
            cfg["transformer.alpha_pattern"] = {f"layers.{layer}.attention.{n}": float(v) for n, v in pattern.items()}
        meta["lora_adapter_metadata"] = json.dumps(cfg)
    path = tmp_path / name
    save_file(state, str(path), metadata=meta)
    return path, parts


def _expected(model, parts, scales, layer=1):
    """A copy of the model with each part's change written into the fused weights (qkv thirds, o)."""
    want = copy.deepcopy(model)
    att = want.layers[layer].attention
    with torch.no_grad():
        for n, (a, b) in parts.items():
            delta = scales[n] * (b @ a)
            if n == "to_out.0":
                att.o.weight += delta
            else:
                i = {"to_q": 0, "to_k": 1, "to_v": 2}[n]
                att.qkv.weight[i * 128:(i + 1) * 128] += delta
    return want


@pytest.mark.parametrize("how", ["alpha_tensors", "alpha_pattern", "uniform"])
@pytest.mark.parametrize("adapter", ["extra", "training_adapter"])
def test_official_split_qkv_lora_with_per_part_alphas_fuses_exactly(tmp_path, how, adapter):
    ours, _ = pair(10)
    rank = 2
    alphas = {"to_q": 1.0, "to_k": 3.0, "to_v": 6.0, "to_out.0": 2.0}
    kw = {"alpha_tensors": dict(alphas=alphas), "alpha_pattern": dict(pattern=alphas, uniform=9.0),
          "uniform": dict(uniform=4.0)}[how]
    path, parts = _split_lora(tmp_path, "official.safetensors", rank=rank, **kw)
    scales = {n: (a if how != "uniform" else 4.0) / rank for n, a in alphas.items()}
    want = _expected(ours, parts, scales)
    attach = L.attach_extra_lora if adapter == "extra" else L.attach_training_adapter
    assert attach(ours, str(path), 1.0, rename=IDEO46.lora_module_name, convert=IDEO46.extra_lora_converter) == 2
    # extras are on while sampling; a training adapter is on whenever they are off
    L.set_extras_enabled(ours, adapter == "extra")
    x, enc = torch.randn(1, 16, 3, 3), torch.randn(1, 5, 40)
    with torch.no_grad():
        got = ours(x, 600.0, enc, None)
        assert torch.allclose(got, want(x, 600.0, enc, None), atol=1e-5, rtol=1e-4)
        # a wrong (uniform) scale would not match: the per-part alphas are in the result
        if how != "uniform":
            flat = _expected(ours if False else pair(10)[0], parts, {n: 2.0 / rank for n in alphas})
            assert (flat(x, 600.0, enc, None) - got).abs().mean() > 1e-5


def test_kohya_names_map_onto_the_port():
    """Fizgig's training adapter (and Fizgig's LoRAs) write lora_unet_layers_N_<module with _>: every module it names,
    one- and two-digit layers alike, is the port's own."""
    for tail, want in (("attention_qkv", "attention.qkv"), ("attention_o", "attention.o"),
                       ("feed_forward_w1", "feed_forward.w1"), ("feed_forward_w2", "feed_forward.w2"),
                       ("feed_forward_w3", "feed_forward.w3")):
        for layer in (0, 7, 33):
            stem = L._module_name(f"lora_unet_layers_{layer}_{tail}")
            assert stem == f"layers.{layer}.{tail}"  # what attach_training_adapter hands the rename
            assert IDEO46.lora_module_name(stem) == f"layers.{layer}.{want}"
    # the names that were already right stay as they are
    for name in ("layers.3.attention.qkv", "layers.12.feed_forward.w2", "layers.3.attention_norm1"):
        assert IDEO46.lora_module_name(name) == name


def test_fizgig_kohya_training_adapter_attaches_to_every_layer_exactly(tmp_path):
    """A training adapter in Fizgig's layout (kohya names, alpha = rank) attaches to all five modules of every layer,
    and the model with it on equals the model with each change written into the weights."""
    ours, _ = pair(11)
    rank, state, deltas = 2, {}, {}
    gen = torch.Generator().manual_seed(3)
    for i in range(len(ours.layers)):
        for tail, module in (("attention_qkv", "attention.qkv"), ("attention_o", "attention.o"),
                             ("feed_forward_w1", "feed_forward.w1"), ("feed_forward_w2", "feed_forward.w2"),
                             ("feed_forward_w3", "feed_forward.w3")):
            lin = ours.get_submodule(f"layers.{i}.{module}")
            down = torch.randn(rank, lin.in_features, generator=gen) * 0.05
            up = torch.randn(lin.out_features, rank, generator=gen) * 0.05
            key = f"lora_unet_layers_{i}_{tail}"
            state[f"{key}.lora_down.weight"], state[f"{key}.lora_up.weight"] = down, up
            state[f"{key}.alpha"] = torch.tensor(float(rank))
            deltas[f"layers.{i}.{module}"] = up @ down
    path = tmp_path / "fizgig_ideogram_4.6_training_adapter.safetensors"
    save_file(state, str(path))
    want = copy.deepcopy(ours)
    with torch.no_grad():
        for name, delta in deltas.items():
            want.get_submodule(name).weight += delta
    n = L.attach_training_adapter(ours, str(path), 1.0, rename=IDEO46.lora_module_name,
                                  convert=IDEO46.extra_lora_converter)
    assert n == len(deltas) == 5 * len(ours.layers)
    L.set_extras_enabled(ours, False)  # training: the adapter is on
    x, enc = torch.randn(1, 16, 3, 3), torch.randn(1, 5, 40)
    with torch.no_grad():
        assert torch.allclose(ours(x, 600.0, enc, None), want(x, 600.0, enc, None), atol=1e-5, rtol=1e-4)


def test_lora_of_the_other_family_is_warned_about(tmp_path, caplog):
    path = tmp_path / "id4.safetensors"
    save_file({"diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.zeros(2, 128),
               "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.zeros(384, 2)}, str(path),
              metadata={"modelspec.architecture": "ideogram-4/lora"})
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        IDEO46.check_lora_file(path)
    assert "Ideogram 4 " in caplog.text and "Ideogram 4.6" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        IDEO4.check_lora_file(path)  # its own family: silent
    assert caplog.text == ""
    path46 = tmp_path / "id46.safetensors"
    save_file({"x": torch.zeros(1)}, str(path46), metadata={"modelspec.architecture": "ideogram-4.6"})
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        IDEO4.check_lora_file(path46)
    assert "Ideogram 4.6" in caplog.text
    assert IDEO46.lora_metadata()["modelspec.architecture"] == "ideogram-4.6"
    assert IDEO4.lora_metadata()["modelspec.architecture"] == "ideogram-4"


# ---------------------------------------------------------------- detection and refusals


def _files(tmp_path):
    ours46, _ = pair(12)
    ours4 = Ideogram4Transformer(**TINY).float().eval()
    f46, f4 = tmp_path / "model_a.safetensors", tmp_path / "model_b.safetensors"
    save_file({k: v.contiguous() for k, v in ours46.state_dict().items()}, str(f46))
    save_file({k: v.contiguous() for k, v in ours4.state_dict().items()}, str(f4))
    return f46, f4


def test_detection_is_by_key_never_by_file_name(tmp_path):
    f46, f4 = _files(tmp_path)
    assert ISF.is_ideogram46_state(torch.load if False else pair(0)[0].state_dict().keys())
    assert ISF.file_family(f46) == "ideogram46" and ISF.file_family(f4) == "ideogram4"
    assert ISF.is_ideogram46_file(f46) and not ISF.is_ideogram46_file(f4)
    assert ISF.is_ideogram4_file(f4) and not ISF.is_ideogram4_file(f46)
    assert archs.arch_from_transformer_file(str(f46)) == "ideogram46"
    assert archs.arch_from_transformer_file(str(f4)) == "ideogram4"
    # a name that says 4.6 on an Ideogram 4 file: the keys win when a file is read
    assert archs.guess_arch_name(TrainConfig(model_source="files", transformer_file=str(f46))) == "ideogram46"
    cfg = ISF.transformer_config_from_state(dict(pair(0)[0].state_dict()))
    assert cfg["ref_in_channels"] == REF_CH
    assert "ref_in_channels" not in ISF.transformer_config_from_state(dict(Ideogram4Transformer(**TINY).state_dict()))


def test_each_family_refuses_the_others_weights(tmp_path):
    f46, f4 = _files(tmp_path)
    with pytest.raises(ValueError, match=r"Ideogram 4\.6 diffusion model, not Ideogram 4"):
        ISF.load_transformer_file(f46, "cpu", "none", torch.float32, family="ideogram4")
    with pytest.raises(ValueError, match=r"Ideogram 4 diffusion model, not Ideogram 4\.6"):
        ISF.load_transformer_file(f4, "cpu", "none", torch.float32, family="ideogram46")
    with pytest.raises(ValueError, match="not an Ideogram 4.6 diffusion model"):
        ISF.check_family({"foo.weight": 1}, "ideogram46")
    # each loads under its own family, and the 4.6 one has the reference path
    m46 = ISF.load_transformer_file(f46, "cpu", "none", torch.float32, family="ideogram46")
    m4 = ISF.load_transformer_file(f4, "cpu", "none", torch.float32)  # (default family: Ideogram 4)
    assert m46.ref_in_channels == REF_CH and hasattr(m46, "ref_latent_proj")
    assert m4.ref_in_channels == 0 and not hasattr(m4, "ref_latent_proj")
    # through the arch (the way the trainer loads a single file)
    assert IDEO46.load_any_transformer(str(f46), "cpu", "none").ref_in_channels == REF_CH
    with pytest.raises(ValueError, match="Ideogram 4.6 diffusion model"):
        IDEO4.load_any_transformer(str(f46), "cpu", "none")
    with pytest.raises(ValueError, match="Ideogram 4 diffusion model"):
        IDEO46.load_any_transformer(str(f4), "cpu", "none")


def _diffusers_dir(tmp_path, name, state, class_name, index=False):
    d = tmp_path / name
    (d / "transformer").mkdir(parents=True)
    (d / "transformer" / "config.json").write_text(json.dumps({"_class_name": class_name}), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in state.items()}, str(d / "transformer" / "diffusion_pytorch_model.safetensors"))
    return d


def test_diffusers_folders_are_told_apart_and_refused_across(tmp_path):
    s46 = {k: v for k, v in pair(13)[0].state_dict().items()}
    s4 = {k: v for k, v in Ideogram4Transformer(**TINY).state_dict().items()}
    for cls in ("Ideogram4Transformer2DModel", "Ideogram46Transformer2DModel", "Ideogram4_6Transformer2DModel"):
        d = _diffusers_dir(tmp_path, f"d46_{cls}", s46, cls)
        assert IL.dir_family(d) == "ideogram46", cls  # (Ideogram 4's class name with 4.6's weights: still 4.6)
    d4 = _diffusers_dir(tmp_path, "d4", s4, "Ideogram4Transformer2DModel")
    assert IL.dir_family(d4) == "ideogram4"
    assert IL.dir_family(tmp_path) is None
    # class names: 4.6's own names only load as 4.6; 4 loads as 4 and, with the reference weights, is refused
    d46 = _diffusers_dir(tmp_path, "d46x", s46, "Ideogram46Transformer2DModel")
    with pytest.raises(ValueError, match="Ideogram 4.6"):
        IL.load_transformer(d46, "cpu", "none", torch.float32)
    assert IL.load_transformer(d46, "cpu", "none", torch.float32, family="ideogram46").ref_in_channels == REF_CH
    d46b = _diffusers_dir(tmp_path, "d46y", s46, "Ideogram4Transformer2DModel")
    with pytest.raises(ValueError, match=r"Ideogram 4\.6 diffusion model, not Ideogram 4"):
        IL.load_transformer(d46b, "cpu", "none", torch.float32)
    with pytest.raises(ValueError, match="Not an Ideogram 4.6 transformer"):
        IL.load_transformer(tmp_path / "d4", "cpu", "none", torch.float32, family="ideogram46") if False else \
            IL.load_transformer(_diffusers_dir(tmp_path, "dz", s4, "SomethingElse"), "cpu", "none", torch.float32,
                                family="ideogram46")
    assert IL.TRANSFORMER_CLASSES == ("Ideogram4Transformer2DModel",)  # the 4.6 names are allowed for 4.6 alone
    assert "Ideogram46Transformer2DModel" in IL.TRANSFORMER_CLASSES_46
    # the arch detection reads the folder
    assert archs.detect_arch(TrainConfig(model_arch="auto", model_path="x"), d46b).name == "ideogram46"
    assert archs.detect_arch(TrainConfig(model_arch="auto", model_path="x"), d4).name == "ideogram4"


# ---------------------------------------------------------------- the family in the config tables


def test_family_names_and_tables():
    assert "ideogram46" in config.ARCH_NAMES and "ideogram46" in archs._ARCHS and "ideogram46" in archs.ARCH_NAMES
    assert config.MODEL_PRESETS["Ideogram-4.6"] == "ideogram-ai/Ideogram-4.6-dev"
    for text in ("ideogram-ai/Ideogram-4.6-dev", "ideogram-ai/Ideogram-4.6-dev-Comfy", "ideogram_4.6_bf16.safetensors",
                 "ideogram_4.6_int8_convrot.safetensors", "Ideogram-4-6", "ideogram46"):
        assert config.family_named_in(text) == "ideogram46", text
    for text in ("ideogram-ai/ideogram-4-fp8", "ideogram4_int8_convrot.safetensors", "unsloth/ideogram-4-fp8",
                 "Ideogram-4"):
        assert config.family_named_in(text) == "ideogram4", text
    assert config.ARCH_FULL_SAMPLE["ideogram46"] == (12, 1.0) == config.ARCH_SAMPLE_DEFAULTS["ideogram46"]
    assert "ideogram46" not in config.ARCH_TURBO and "ideogram46" not in config.ARCH_TURBO_DEFAULT_OFF
    # Fizgig's training adapter by default (4.83.0); ostris' stays a file to pick; Ideogram 4 has none
    assert config.ARCH_TRAINING_ADAPTER["ideogram46"] == {
        "repo": "ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
        "file": "fizgig_ideogram_4.6_training_adapter.safetensors", "finetune": True}
    assert config.IDEOGRAM46_OSTRIS_ADAPTER == {"repo": "ostris/ideogram_4_training_adapter",
                                                "file": "ideogram46_training_adapter_v1.safetensors"}
    assert config.training_adapter_for("ideogram46") == ("ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                                                         "fizgig_ideogram_4.6_training_adapter.safetensors")
    assert "ideogram4" not in config.ARCH_TRAINING_ADAPTER and config.training_adapter_for("ideogram4") is None
    assert config.ARCH_DEFAULT_TARGETS["ideogram46"] == config.ARCH_DEFAULT_TARGETS["ideogram4"]
    assert "adaln" not in config.ARCH_DEFAULT_TARGETS["ideogram46"]
    assert config.COMFY_REPOS["ideogram46"] == "ideogram-ai/Ideogram-4.6-dev-Comfy"
    assert config.COMFY_DIFFUSION_QUANTS["ideogram46"] == ("int8_convrot", "bf16")
    assert config.COMFY_TEXT_ENCODER_QUANTS["ideogram46"] == ("int8_convrot", "bf16")
    assert config.COMFY_VAE_REPOS == {"ideogram46": "Comfy-Org/Ideogram-4"}
    assert runplan.FAMILY_MODEL["ideogram46"][2] == {"ref_in_channels": 512}
    assert remoterender.FAMILY_DIRS["ideogram46"] == "ideogram4"
    # left out on purpose: no test of token_keep with 4.6 in the suite yet (tests/test_background_kept.py _FORWARDS)
    assert capabilities.BACKGROUND_KEPT["ideogram46"] == 1 == capabilities.BACKGROUND_KEPT["ideogram4"]
    assert get_arch_name(TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev")) == "ideogram46"
    assert get_arch_name(TrainConfig(model_path="ideogram-ai/ideogram-4-fp8")) == "ideogram4"


def get_arch_name(cfg):
    return archs.get_arch(cfg).name


def test_downloads_for_ideogram46_and_ideogram4_unchanged():
    plan = {f: (r, p) for f, r, p in comfy_files.planned_downloads(TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev"))}
    assert plan["transformer_file"] == ("ideogram-ai/Ideogram-4.6-dev-Comfy",
                                        "diffusion_models/ideogram_4.6_int8_convrot.safetensors")
    assert plan["text_encoder_file"] == ("Comfy-Org/Qwen-Image-2.1", "text_encoders/qwen3vl_8b_int8_convrot.safetensors")
    assert plan["vae_file"] == ("Comfy-Org/Ideogram-4", "vae/flux2-vae.safetensors")  # the ungated repo
    assert plan["training_adapter"] == ("ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                                        "fizgig_ideogram_4.6_training_adapter.safetensors")
    assert set(plan) == {"transformer_file", "text_encoder_file", "vae_file", "training_adapter"}  # no turbo LoRA
    bf16 = {f: p for f, _, p in comfy_files.planned_downloads(
        TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", model_file_quant="bf16"))}
    assert bf16["transformer_file"] == "diffusion_models/ideogram_4.6_bf16.safetensors"
    with pytest.raises(ValueError, match="fp8_scaled"):
        comfy_files.planned_downloads(TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", model_file_quant="fp8_scaled"))
    auto = {f for f, _, _ in comfy_files.planned_downloads(
        TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", training_adapter="auto", turbo_lora="auto"))}
    assert "training_adapter" in auto and "turbo_lora" not in auto
    # a fine-tune keeps it too, as Fizgig trains it (as Z-Image Turbo's does)
    ft = {f: (r, p) for f, r, p in comfy_files.planned_downloads(
        TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", finetune=True))}
    assert ft["training_adapter"] == plan["training_adapter"] and config.training_adapter_in_finetune("ideogram46")
    qft = {f for f, _, _ in comfy_files.planned_downloads(
        TrainConfig(model_path="Qwen/Qwen-Image-2.1", model_arch="qwen_image21", finetune=True))}
    assert "training_adapter" not in qft and not config.training_adapter_in_finetune("qwen_image21")
    # a file or none you set stays yours
    for cfg in (TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", training_adapter="C:/x/ostris.safetensors"),
                TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev", training_adapter="")):
        assert "training_adapter" not in {f for f, _, _ in comfy_files.planned_downloads(cfg)}
    old = {f: (r, p) for f, r, p in comfy_files.planned_downloads(TrainConfig(model_path="ideogram-ai/ideogram-4-fp8"))}
    assert old["vae_file"] == ("Comfy-Org/Ideogram-4", "vae/flux2-vae.safetensors")
    assert old["transformer_file"][1] == "diffusion_models/ideogram4_int8_convrot.safetensors"
    assert old["turbo_lora"][0] == "ostris/ideogram_4_turbotime_lora"


def test_arch_overrides():
    assert (IDEO46.name, IDEO46.label, IDEO46.modelspec) == ("ideogram46", "Ideogram 4.6", "ideogram-4.6")
    assert IDEO46.default_targets == IDEO4.default_targets
    assert IDEO46.EMBED == (*IDEO4.EMBED, "ref_latent_proj") and IDEO4.EMBED == archs.Ideogram4Arch.EMBED
    model = Ideogram4Transformer(**TINY46)
    names = IDEO46.lora_module_names(model, ["embed"], None)
    assert "ref_latent_proj" in names and "input_proj" in names
    assert "ref_latent_proj" not in IDEO46.lora_module_names(model, ["q", "o"], None)
    assert IDEO46.lora_module_names(model, ["q"], None) == IDEO4.lora_module_names(model, ["q"], None)
    # the loading module is bound to the family; Ideogram 4's is the module itself
    assert IDEO4._loading is IL and IDEO46._loading is not IL
    assert IDEO46._loading.encode_prompts.keywords == {"family": "ideogram46"}
    assert IL.for_family("ideogram46") is IL.for_family("ideogram46")
    with pytest.raises(ValueError):
        IL.for_family("ideogram5")


# ---------------------------------------------------------------- captions and the empty prompt


def test_captions_plain_unchanged_json_compacted_trigger_in_front():
    plain = "a red fox in snow, soft light"
    assert IDEO46.clean_prompt  # (.json caption files)
    assert P.as_prompt46(plain) == plain  # no JSON wrap, no change
    assert P.as_prompt46("  spaced  ") == "  spaced  "
    jtext = '{ "high_level_description" : "a fox", "elements": [] }'
    assert P.as_prompt46(jtext) == P.compact(P.parse_caption(jtext)) and " : " not in P.as_prompt46(jtext)
    assert P.as_prompt46("") == "" and P.as_prompt46("   ") == ""
    assert P.as_prompt46(plain) != P.as_caption(plain) and P.as_caption(plain).startswith("{")  # Ideogram 4 wraps
    assert IDEO46.add_trigger(plain, "ohwx") == "ohwx, a red fox in snow, soft light"
    assert IDEO46.add_trigger(plain, "") == plain and IDEO46.add_trigger("", "ohwx") == "ohwx"
    wrapped = P.compact(P.wrap_plain("a fox"))
    got = IDEO46.add_trigger(wrapped, "ohwx")
    assert got == IDEO4.add_trigger(wrapped, "ohwx") and "ohwx" in got  # JSON: as Ideogram 4
    out = IDEO46.clean_prompt('{ "high_level_description": "a fox" }')
    assert out == P.compact({"high_level_description": "a fox"})
    assert IDEO46.clean_prompt("not json") == "not json"
    assert IDEO4.clean_prompt('{ "high_level_description": "a fox" }') == out  # the same for a JSON caption file


class _Encoding(dict):
    """A tokenizer's output: keys, and the same as attributes."""

    def __getattr__(self, name):
        return self[name]


class _CharTokenizer:
    """A one-token-per-character tokenizer standing in for Qwen's (the chat markers are split, which is fine here)."""

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None, return_tensors=None,
                 return_offsets_mapping=False):
        text = text[0] if isinstance(text, list) else text
        ids = [ord(c) % 256 for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        out = _Encoding(input_ids=torch.tensor([ids]) if return_tensors else ids,
                        offset_mapping=[(i, i + 1) for i in range(len(ids))])
        return out


class _FakeEncoder(torch.nn.Module):
    """36 identity layers over a 4096-wide embedding: enough for encode_prompts' taps."""

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(256, 4096)
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(36)])

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


def test_empty_prompt_goes_through_the_chat_template_and_has_tokens():
    tok = _CharTokenizer()
    ids = IL._prompt_ids(tok, "", 1024)
    template = "<|im_start|>user\n" + "<|im_end|>\n<|im_start|>assistant\n"  # Ideogram's _tokenize("") text
    assert "".join(chr(int(i)) for i in ids[0]) == "".join(chr(ord(c) % 256) for c in template)
    enc = _FakeEncoder()
    e46 = IL.encode_prompts(enc, tok, ["", "a fox"], 1024, "ideogram46")
    assert e46[0].shape == (len(template), IL.TEXT_DIM) and e46[1].shape[0] > e46[0].shape[0]
    # Ideogram 4: the empty prompt has no tokens (unchanged)
    e4 = IL.encode_prompts(enc, tok, ["", "a fox"], 1024)
    assert e4[0].shape == (0, IL.TEXT_DIM)
    # through the arch the trainer uses: caption dropout and the negative are the empty text, encoded
    assert IDEO46.empty_prompt == "" and IDEO46.default_negative == ""
    assert IDEO4.empty_prompt == P.EMPTY_CAPTION
    got = IDEO46.encode_prompt(enc, tok, IDEO46.empty_prompt, 1024)
    assert got.shape[0] == len(template)
    text, offsets, drop, length = IDEO46.prompt_tokens(tok, "", 1024)
    assert text == "<|im_start|>user\n" and offsets == [] or text.startswith("<|im_start|>user\n")
    assert length == len(IL.PROMPT_SUFFIX) + len(offsets)
    # a plain caption is encoded as written (no JSON wrapper tokens)
    plain_ids = IL._prompt_ids(tok, P.as_prompt46("a fox"), 1024)
    assert "".join(chr(int(i)) for i in plain_ids[0]) == "".join(
        chr(ord(c) % 256) for c in "<|im_start|>user\na fox" + IL.PROMPT_SUFFIX)
    # padding and the model: an empty-prompt row is a real (short) conditioning sequence
    embeds, mask = IL.pad_embeds([e46[0], e46[1]])
    assert bool(mask[0].sum() == len(template))


def test_text_caches_of_the_two_families_are_separate():
    from rulztrainer import dataset as D

    c46 = TrainConfig(model_path="ideogram-ai/Ideogram-4.6-dev")
    c4 = TrainConfig(model_path="ideogram-ai/ideogram-4-fp8")
    assert D.text_cache_path(c46, "a fox") != D.text_cache_path(c4, "a fox")
    assert D.empty_text_path(c46) != D.empty_text_path(c4)
    assert D.dropout_prompt(c46) == ""
    from rulztrainer.dataset import ideogram4_caption_warning

    assert ideogram4_caption_warning([], c46) is None  # (Ideogram 4's short-caption warning does not apply)
