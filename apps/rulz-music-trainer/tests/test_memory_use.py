"""Peak memory: what may be alive at once, and that the memory-saving paths give the same numbers (CPU, tiny models)."""
import gc
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rulzmusic.common import quant
from rulzmusic.core import losses


def saved_bytes(fn):
    """(result, bytes of the distinct tensors autograd keeps for the backward of `fn()`)."""
    seen = {}

    def pack(t):
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, sum(seen.values())


# ---- int8 base weights

def test_quantizing_frees_each_full_weight_before_the_next_layer(monkeypatch):
    model = nn.Sequential(*[nn.Linear(64, 64, dtype=torch.bfloat16) for _ in range(5)])
    weights = [weakref.ref(m.weight) for m in model]
    alive = []
    real = quant.quantize_weight

    def spy(*args, **kw):
        alive.append(sum(w() is not None for w in weights))
        return real(*args, **kw)

    monkeypatch.setattr(quant, "quantize_weight", spy)
    assert quant.quantize_module_linears(model, "int8", min_dim=16) == 5
    assert alive == [5, 4, 3, 2, 1]
    assert all(isinstance(m, quant.QuantLinear) for m in model)


# ---- losses

def old_masked_ce(logits, targets, mask):
    logits = logits.float()
    keep = mask.bool()
    logits = torch.where(keep.unsqueeze(-1), logits, torch.zeros(()))
    safe = torch.where(keep, targets, torch.zeros_like(targets)).long()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), safe.reshape(-1), reduction="none")
    ce = torch.where(keep.reshape(-1), ce, torch.zeros(()))
    return ce.sum() / keep.sum().clamp(min=1)


@pytest.mark.parametrize("rows", [100, 1024, 1025, 3000])
def test_masked_ce_in_chunks_is_the_same_loss_and_gradient(rows):
    g = torch.Generator().manual_seed(rows)
    logits = (4 * torch.randn(1, rows, 257, generator=g)).to(torch.bfloat16)
    mask = torch.rand(1, rows, generator=g) > 0.2
    logits[~mask] = float("nan")  # masked rows never reach the loss or the gradient
    targets = torch.randint(0, 257, (1, rows), generator=g).masked_fill(~mask, -7)
    a, b = logits.clone().requires_grad_(), logits.clone().requires_grad_()
    old, new = old_masked_ce(a, targets, mask), losses.masked_ce(b, targets, mask)
    old.backward()
    new.backward()
    assert torch.equal(old, new) and torch.equal(a.grad, b.grad) and torch.isfinite(b.grad).all()


def test_masked_ce_does_not_keep_float32_copies_of_the_logits():
    logits = torch.randn(1, 4096, 257, requires_grad=True)
    targets, mask = torch.zeros(1, 4096, dtype=torch.long), torch.ones(1, 4096, dtype=torch.bool)
    _, old = saved_bytes(lambda: old_masked_ce(logits.to(torch.bfloat16), targets, mask))
    _, new = saved_bytes(lambda: losses.masked_ce(logits.to(torch.bfloat16), targets, mask))
    copy = logits.numel() * 4
    assert old >= copy and new < 0.6 * copy  # only the bf16 logits themselves


def test_yue2_ar_loss_keeps_no_log_probabilities_and_is_the_same_loss_and_gradient():
    import test_yue2

    stage = test_yue2.tiny_stage()
    model = stage.load_trainable(None)["yue2"]
    params = {n: p for n, p in model.named_parameters() if p.requires_grad and n.startswith("ar.")}
    for i, p in enumerate(params.values()):
        nn.init.normal_(p, std=0.02, generator=torch.Generator().manual_seed(i))
    prompt, song = torch.arange(1, 9), torch.randint(0, 1000, (700,), generator=torch.Generator().manual_seed(5))

    def old_loss():
        embeds, targets = stage._inputs(model, prompt, song)
        cache, hidden = model.ar.prefill(embeds, return_hidden=True)
        assert len(cache) == len(model.ar.model.layers)  # renders still get theirs
        n = targets.shape[0]
        hidden = hidden[0, -n - 1: -1]
        total = hidden.new_zeros((), dtype=torch.float32)
        for s0 in range(0, n, 512):
            logits = model.ar.model.lm_head(hidden[s0: s0 + 512]).float()
            total = total + F.cross_entropy(logits, targets[s0: s0 + 512], reduction="sum")
        return total / n

    def run(fn):
        model.zero_grad(set_to_none=True)
        loss, kept = saved_bytes(fn)
        loss.backward()
        return loss.detach(), kept, {n: p.grad.clone() for n, p in params.items() if p.grad is not None}

    loss_a, kept_a, grads_a = run(old_loss)
    loss_b, kept_b, grads_b = run(lambda: stage.ar_loss(model, prompt, song))
    assert grads_a and set(grads_a) == set(grads_b)
    assert torch.equal(loss_a, loss_b) and all(torch.equal(grads_a[n], grads_b[n]) for n in grads_a)
    vocab = model.ar.model.lm_head.out_features
    assert kept_a - kept_b >= 0.9 * 701 * vocab * 4


# ---- gradients

def test_gradients_are_gone_before_the_step_callbacks():
    """The callbacks of a step save and render: the gradients must not sit beside them."""
    import test_heartmula
    from rulzmusic.core.loop import LoopConfig, train

    stage = test_heartmula.tiny_stage()
    items = test_heartmula.train_items(stage)
    nets = stage.load_trainable(None)
    seen = []
    train(stage, items, LoopConfig(steps=2, lr=1e-3, batch_size=1, timestep_mode="uniform", caption_dropout=0.0),
          nets=nets, on_step=lambda *a, **k: seen.append(sum(p.grad is not None for p in nets["heartmula"].parameters())))
    assert seen == [0, 0]


# ---- HeartMuLa

def test_heartmula_generation_drops_each_old_cache_as_its_layer_grows_it():
    import test_heartmula

    torch.manual_seed(0)
    model = test_heartmula.HeartMuLa(test_heartmula.tiny_config()).float()
    backbone = model.backbone
    g = torch.Generator().manual_seed(0)
    h = torch.randn(1, 6, 64, generator=g)
    with torch.no_grad():
        full, _ = backbone(h, torch.arange(6)[None])
        _, caches = backbone(h[:, :5], torch.arange(5)[None], use_cache=True)
        old = [weakref.ref(c[0]) for c in caches]
        out, new = backbone(h[:, 5:], torch.tensor([[5]]), caches, use_cache=True)
    assert caches == [None] * len(caches) and all(o() is None for o in old) and len(new) == len(old)
    assert torch.allclose(out[:, -1], full[:, -1], atol=1e-5)


def heart_render(tmp_path, monkeypatch, room: bool, fail: str = ""):
    import test_heartmula

    stage = test_heartmula.tiny_stage()
    nets = stage.load_trainable(None)
    model, log = nets["heartmula"], []
    real = model.to

    def to(where):
        log.append(f"model {where}")
        if fail == "park" and len(log) == 1:
            raise RuntimeError("out of memory")
        return real(where)

    monkeypatch.setattr(model, "to", to)

    class Codec(test_heartmula.FakeCodec):
        def detokenize(self, codes, steps):
            log.append("decode")
            if fail == "decode":
                raise RuntimeError("out of memory")
            return super().detokenize(codes, steps)

        def offload(self):
            log.append("codec off")

    stage._codec, stage.files = Codec(), types.SimpleNamespace()
    monkeypatch.setattr(stage, "_codec_needs_room", lambda device: not room)
    prompts = [{"name": n, "caption": "pop", "lyrics": ""} for n in ("a", "b")]
    try:
        out = stage.render_all(nets, prompts, 0.4, 7, 2, 1.0, tmp_path, 3)
    except RuntimeError:
        out = None
    return out, log


def test_heartmula_waits_in_ram_during_the_decode_only_when_the_vram_is_short(tmp_path, monkeypatch):
    out, log = heart_render(tmp_path / "a", monkeypatch, room=True)
    assert len(out) == 2 and log == ["decode", "decode", "codec off"]
    out, log = heart_render(tmp_path / "b", monkeypatch, room=False)
    assert len(out) == 2 and log == ["model cpu", "decode", "codec off", "model cpu"] * 2 + ["codec off"]
    for fail in ("decode", "park"):  # either way the model comes back, for the training that goes on
        out, log = heart_render(tmp_path / fail, monkeypatch, room=False, fail=fail)
        assert out is None and log == ["model cpu", *(["decode"] if fail == "decode" else []), "codec off", "model cpu"]


# ---- ACE-Step

def test_ace_render_with_given_hints_is_the_same_audio_as_with_computed_ones(tmp_path):
    import inspect

    from test_acestep15_stage import tiny_stage

    def latents(drop_hints):
        torch.manual_seed(0)
        stage = tiny_stage()
        model = stage.load_trainable(None)["dit"]
        model.eval()
        hidden = model.config.text_hidden_dim
        g = torch.Generator().manual_seed(1)
        stage._tokenizer_and_text_encoder = lambda device, dtype: (None, None)
        text, words = torch.randn(1, 6, hidden, generator=g), torch.randn(1, 6, hidden, generator=g)
        stage._encode_text = lambda *a, **k: (text.to(model.null_condition_emb.dtype), torch.ones(1, 6))
        stage._encode_lyrics = lambda *a, **k: (words.to(model.null_condition_emb.dtype), torch.ones(1, 6))
        got = []
        codec = types.SimpleNamespace(decode=lambda z: (got.append(z.clone()), torch.zeros(1, 2, 480))[1])
        stage.get_codec = lambda: codec
        silence = torch.randn(1, 40, 64, generator=g)
        stage.silence_latent = lambda: silence
        ran = []
        model.tokenizer.register_forward_hook(lambda *a: ran.append(1))
        model.detokenizer.register_forward_hook(lambda *a: ran.append(1))
        real = model.generate_audio
        if drop_hints:
            def generate_audio(**kw):
                kw.pop("precomputed_lm_hints_25Hz")
                return real(**kw)

            generate_audio.__signature__ = inspect.signature(real)
            model.generate_audio = generate_audio
        stage.render_all({"dit": model}, [{"name": "a", "caption": "x"}], 0.8, 3, 2, 4.0, tmp_path, 0)
        return got[0], len(ran)

    old, ran_old = latents(drop_hints=True)
    new, ran_new = latents(drop_hints=False)
    assert ran_old and not ran_new
    assert torch.equal(old, new) and torch.isfinite(new).all()


# ---- Stable Audio 3

def test_sa3_decode_leaves_the_same_encoder_in_system_ram(tmp_path, monkeypatch):
    import rulzmusic.families.stableaudio3.family as fam
    import rulzmusic.families.stableaudio3.vendor.loading_utils as loading

    moves = []

    class Part(nn.Linear):
        def __init__(self, label):
            super().__init__(2, 2)
            self.label = label

        def to(self, *args, **kw):
            moves.append(self.label)
            return super().to(*args, **kw)

    class Same(nn.Module):
        def __init__(self):
            super().__init__()
            self.bottleneck, self.encoder, self.decoder = Part("bottleneck"), Part("encoder"), Part("decoder")

        def to(self, *args, **kw):
            moves.append("all")
            return super().to(*args, **kw)

        def decode_audio(self, latents, chunked):
            return latents[:, :2]

    monkeypatch.setattr(loading, "load_autoencoder", lambda *a, device: Same())
    codec = fam.StableAudio3Codec(tmp_path / "c.json", tmp_path / "m.safetensors", device="cpu", chunked=False)
    for _ in range(2):
        codec.decode(torch.zeros(1, 4, 256))
        assert moves == ["bottleneck", "decoder"]
        codec.decode(torch.zeros(1, 4, 256))
        assert len(moves) == 2  # nothing moves twice
        codec.offload()
        assert moves[2:] == ["all"]
        moves.clear()
    codec.decode(torch.zeros(1, 4, 256))
    moves.clear()
    assert codec.autoencoder is codec._autoencoder and moves == ["all"]  # an encode brings the encoder too


# ---- scoring models

def test_only_one_scoring_model_is_on_the_device_at_a_time(tmp_path):
    from test_probes import Fakes, _render

    fakes = Fakes()
    on, peak = set(), []
    for name, make in list(fakes.factories.items()):
        def build(device, name=name, make=make):
            model = make(device)
            real = model.to

            def to(where):
                (on.discard if where == "cpu" else on.add)(name)
                peak.append(len(on))
                return real(where)

            model.to = to
            on.add(name)
            peak.append(len(on))
            return model

        fakes.factories[name] = build
    scorer = fakes.scorer(tmp_path)
    for step in (0, 20):
        renders = [_render(step, p, s) for p in ("neutral", "in_style") for s in (1, 2)]
        records = scorer.score_set(step, renders)
        assert [(r["probe"], r["seed"]) for r in records] == [(r["probe"], r["seed"]) for r in renders]
        assert all(r["aesthetics"] and r["style_train"] is not None and r["wer"] is not None for r in records)
        assert not on
    assert max(peak) == 1


def test_an_unreadable_render_is_reported_once_and_the_others_keep_their_scores(tmp_path, caplog):
    from test_probes import Fakes, _render

    fakes = Fakes()
    real = fakes.world.load_audio

    def load(path):
        if "broken" in Path(path).name:
            raise OSError("bad file")
        return real(path)

    fakes.world.load_audio = load
    scorer = fakes.scorer(tmp_path)
    bad, good = scorer.score_set(0, [_render(0, "neutral", 1) | {"path": "x/broken.wav"}, _render(0, "in_style", 1)])
    assert bad["aesthetics"] is None and bad["style_train"] is None and good["aesthetics"] is not None
    assert "neutral" not in scorer.baseline and "in_style" in scorer.baseline
    assert sum("cannot read" in r.getMessage() for r in caplog.records) == 1


def test_a_render_that_vanishes_after_the_first_pass_keeps_its_step_zero_baseline(tmp_path):
    from test_probes import Fakes, _render

    fakes = Fakes()
    real, reads = fakes.world.load_audio, []

    def load(path):
        if "neutral" in Path(path).name:
            reads.append(path)
            if len(reads) > 1:
                raise OSError("gone")
        return real(path)

    fakes.world.load_audio = load
    scorer = fakes.scorer(tmp_path)
    record, = scorer.score_set(0, [_render(0, "neutral", 1)])
    assert record["style_train"] is not None and record["aesthetics"] is None
    assert scorer.baseline["neutral"]["1"]["style_train"] == record["style_train"]


# ---- stems

def test_apply_model_keep_returns_exactly_those_sources():
    from test_prep_stems import tiny_model

    from rulzmusic.prep.vendor.demucs.apply import apply_model

    model = tiny_model()
    mix = torch.randn(1, 2, 50000, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        whole = apply_model(model, mix, device="cpu")
        some = apply_model(model, mix, device="cpu", keep=[3, 0])
    assert torch.equal(some, whole[:, [3, 0]])


def test_separation_leaves_the_callers_audio_alone():
    from test_prep_stems import tiny_model

    from rulzmusic.prep import stems

    wave = (np.random.default_rng(2).standard_normal((2, 30000)) * 0.1).astype(np.float32)
    before = wave.copy()
    stems.Separator.from_models([tiny_model()], [[1., 1., 1., 1.]]).separate(wave, 44100)
    gc.collect()
    assert np.array_equal(wave, before)
