"""MiniMax H3 first / last frame (fl2va) clip samples without model weights (rulztrainer/h3/keyframes.py): the keyframe
forward against diffusers' MiniMaxH3Transformer3DModel on the pipeline's own fl2va layout (build_packed_sequence with
keyframe_anchors, build_row_timesteps with the conditioning time), tiny random config, fp32; the no-keyframe path
against the plain forward bit for bit; that the training graphs, block swap's hooks and a model split are left as
they were; the sampler, the arch's dispatch, the settings, the trainer's jobs, the WebUI and the check script.

Optional: with RULZ_FIZGIG_SRC naming a Fizgig checkout's src folder (Apache 2.0 project; its minimax/model.py is
GPL-3.0, used here only as an oracle and never copied), the same keyframe forward against Fizgig's MiniMaxH3DiT."""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.h3 import keyframes as K  # noqa: E402
from rulztrainer.h3 import sampler as S  # noqa: E402
from rulztrainer.h3.model import (AUDIO_TAG, TEXT_TAG, VIDEO_TAG, MiniMaxH3Transformer, audio_sigma,  # noqa: E402
                                  patchify, pixel_frames, unpatchify)

TINY = dict(hidden_size=48, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
            ffn_hidden_size=64, latents_dim=24, audio_latents_dim=32, text_dim=40, timestep_input_dim=256,
            time_embed_hidden_size=56, time_embed_dim=24, rope_inv_freq_len=4)
T, H, W = 7, 4, 6  # 22 pixel frames, 2 x 3 tokens per latent frame
TOL = dict(atol=2e-5, rtol=1e-4)


def tiny(seed=0, std=0.2, dtype=torch.float32):
    torch.manual_seed(seed)
    m = MiniMaxH3Transformer(**TINY)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, std)
    m.audio_silence = torch.randn(4, 32, generator=torch.Generator().manual_seed(5))
    return m.to(dtype).eval()


def inputs(seed=3, batch=1, text=9):
    g = torch.Generator().manual_seed(seed)
    clip = torch.randn(batch, 24, T, H, W, generator=g)
    enc = torch.randn(batch, text, 40, generator=g)
    n_audio = 2 * MiniMaxH3Transformer(**TINY).audio_frames_for(T)
    audio = torch.randn(batch, n_audio, 32, generator=g)
    first, last = torch.randn(1, 24, H, W, generator=g), torch.randn(1, 24, H, W, generator=g)
    return clip, enc, audio, first, last


# ---------------------------------------------------------------- diffusers' fl2va layout as the reference
def diffusers_pair(seed=0):
    diffusers = pytest.importorskip("diffusers")
    from rulztrainer.h3 import convert as C

    cfg = dict(num_attention_heads=2, attention_head_dim=32, hidden_size=48, num_layers=2, num_refiner_layers=1,
               ffn_dim=64, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=40, freq_dim=256,
               time_embed_hidden_dim=56, time_embed_dim=24, rope_freq_dim=4, rope_theta=10000.0)
    torch.manual_seed(seed)
    ref = diffusers.MiniMaxH3Transformer3DModel(**cfg).float().eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.2)
    ours = MiniMaxH3Transformer(**C.diffusers_config_to_port(cfg)).float().eval()
    missing, unexpected = ours.load_state_dict(C.diffusers_to_port(dict(ref.state_dict())), strict=True)
    assert not missing and not unexpected
    return ours, ref


def diffusers_layout(n_text, anchors, n_audio_latents):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    return MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.full((n_text,), TEXT_TAG), num_latent_frames=T, latent_height=H, latent_width=W,
        num_audio_latents=n_audio_latents, patch_size=(1, 2, 2), audio_channels=2, audio_tag=AUDIO_TAG,
        video_tag=VIDEO_TAG, keyframe_anchors=tuple(anchors))


def diffusers_call(ref, clip, sigma, enc, audio, cond):
    """diffusers' forward of one clip with keyframe rows: cond [(anchor "first" / "last", rows [N, 96])] already
    blended, packed in front of the generated video rows as MiniMaxH3FL2VAPrepareLatentsStep does, the rows at
    max(t, 0.999). Returns the data-ward video velocity [1, 24, T, h, w] and the audio rows'."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3SetTimestepsStep,
                                                                       patchify_video_latents)

    n_text = enc.shape[1]
    pos, tags, vid_idx, aud_idx, txt_idx, n_cv, n_ca = diffusers_layout(n_text, [a for a, _ in cond],
                                                                         audio.shape[1] // 2)
    t_v = 1.0 - float(sigma)
    t_a = 1.0 - float(audio_sigma(torch.tensor(float(sigma))))
    ts, idx = MiniMaxH3SetTimestepsStep.build_row_timesteps(vid_idx, aud_idx, n_cv, n_ca, n_text, t_v, t_a,
                                                            max(t_v, 0.999), 1.0)
    rows = patchify_video_latents(clip, (1, 2, 2))
    hidden = torch.cat([r for _, r in cond] + [rows]).unsqueeze(0)
    out = ref(hidden_states=hidden, audio_hidden_states=audio, encoder_hidden_states=enc, timestep=ts,
              timestep_indices=idx, token_tags=tags, position_ids=pos.float(), video_indices=vid_idx,
              audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
    video = out[0][0, n_cv:].unflatten(0, (T, -1))
    frames = unpatchify(video, 24, H, W)  # [T, 24, h, w]
    return frames.transpose(0, 1).unsqueeze(0), out[1]


def test_layout_matches_the_fl2va_pipeline():
    pytest.importorskip("diffusers")
    model = MiniMaxH3Transformer(**TINY)
    last = pixel_frames(T) - 1
    n_audio = model.audio_frames_for(T)
    for n_text in (9, 1):
        for anchors, idx in ((("first",), [0]), (("first", "last"), [0, last]), (("last",), [last])):
            pos = diffusers_layout(n_text, anchors, n_audio)[0]
            got = K.keyframe_positions(model, torch.tensor([n_text]), n_text, H, W, T, idx)[0]
            assert got.shape == pos.shape
            # diffusers sums the last anchor's time pairwise (its comment: the last ulp may differ); the model reads
            # the positions in fp32, where they agree bit for bit
            assert torch.equal(got.float(), pos.float())
            assert torch.allclose(got, pos, atol=1e-12, rtol=0)
    # the clip's own rows are where the plain forward puts them; the keyframe block sits right after the text
    plain = model.positions(torch.tensor([5]), 5, H, W, T)[0]
    got = K.keyframe_positions(model, torch.tensor([5]), 5, H, W, T, [0])[0]
    n = (H // 2) * (W // 2)
    assert torch.equal(got[:5], plain[:5]) and torch.equal(got[5 + n:], plain[5:])
    assert torch.equal(got[5:5 + n, 0], torch.full((n,), 5.0, dtype=torch.float64))
    # patchify: a clip's rows are diffusers' (frame-major, each frame row-major)
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    clip = torch.randn(1, 24, T, H, W)
    ours = patchify(clip.transpose(1, 2).flatten(0, 1)).flatten(0, 1)
    assert torch.equal(ours, patchify_video_latents(clip, (1, 2, 2)))


@pytest.mark.parametrize("sigma", [0.93, 0.4, 0.0004])  # (at 0.0004 the keyframe rows share the video's time)
def test_keyframe_forward_matches_diffusers(sigma):
    ours, ref = diffusers_pair()
    clip, enc, audio, first, last = inputs()
    p_last = pixel_frames(T) - 1
    rows_first, rows_last = K.condition_rows(first, 7), K.condition_rows(last, 7)
    with torch.no_grad():
        plain = ours(clip, sigma * 1000.0, enc, None, audio_states=audio)
        for cond, kf in (([("first", rows_first)], [(0, rows_first)]),
                         ([("first", rows_first), ("last", rows_last)], [(0, rows_first), (p_last, rows_last)]),
                         ([("last", rows_last)], [(p_last, rows_last)])):
            want, want_audio = diffusers_call(ref, clip, sigma, enc, audio, cond)
            got, got_audio = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, kf, audio_states=audio,
                                                 return_audio=True)
            assert torch.allclose(got, -want, **TOL)  # noise-ward = -(data-ward)
            assert torch.allclose(got_audio, -want_audio, **TOL)
            assert (got - plain).abs().max() > 50 * TOL["atol"]  # (the keyframes do change the clip)


def test_the_reference_comparison_catches_a_wrong_time_or_place(monkeypatch):
    ours, ref = diffusers_pair()
    clip, enc, audio, first, _ = inputs()
    rows = K.condition_rows(first, 7)
    sigma = 0.6
    with torch.no_grad():
        want, _ = diffusers_call(ref, clip, sigma, enc, audio, [("first", rows)])
        good = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [(0, rows)], audio_states=audio)
        moved = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [(1, rows)], audio_states=audio)
        monkeypatch.setattr(K, "COND_TIME", 0.0)  # the keyframe rows at the clip's own time instead of 0.999
        early = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [(0, rows)], audio_states=audio)
    assert torch.allclose(good, -want, **TOL)
    noise_floor = (good + want).abs().max()
    for wrong in (moved, early):
        assert not torch.allclose(wrong, -want, **TOL)
        assert (wrong + want).abs().max() > 100 * noise_floor


@pytest.mark.skipif(not os.environ.get("RULZ_FIZGIG_SRC"), reason="RULZ_FIZGIG_SRC (a Fizgig src folder) not set")
def test_keyframe_forward_matches_fizgig():
    sys.path.insert(0, os.environ["RULZ_FIZGIG_SRC"])
    FM = pytest.importorskip("fizgig.minimax.model")
    ours = tiny()
    ref = FM.MiniMaxH3DiT(FM.MiniMaxH3Config(**TINY)).float().eval()
    missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
    assert set(missing) == {"rope.inv_freq"} and not unexpected
    clip, enc, audio, first, last = inputs()
    p_last = pixel_frames(T) - 1
    role = {0: 1, p_last: 0}  # Fizgig's keyframe noise seeds (first 1, last 0)
    with torch.no_grad():
        for sigma in (0.97, 0.6, 0.0005):
            for kfs in ([(0, first)], [(0, first), (p_last, last)]):
                rows = [(i, K.condition_rows(z, role[i])) for i, z in kfs]
                got, got_audio = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, rows,
                                                     audio_states=audio, return_audio=True)
                want, want_audio = ref(clip, torch.tensor([1.0 - sigma]), enc, audio_rows=audio[0],
                                       return_audio=True, keyframes=[(i, z.unsqueeze(2)) for i, z in kfs])
                assert torch.allclose(got, -want, **TOL)
                assert torch.allclose(got_audio[0], -want_audio, **TOL)


# ---------------------------------------------------------------- the plain path stays as it is
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_no_keyframe_is_the_plain_forward_bit_for_bit(dtype):
    model = tiny(dtype=dtype)
    clip, enc, audio, _, _ = inputs(batch=2)
    mask = torch.ones(2, enc.shape[1], dtype=torch.bool)
    mask[1, 6:] = False
    clip, enc = clip.to(dtype), enc.to(dtype)
    with torch.no_grad():
        for sigma in (0.9, 0.2):
            want = model(clip, torch.tensor([sigma * 1000.0, 300.0]), enc, mask, audio_states=audio,
                         return_audio=True)
            got = K.forward_keyframes(model, clip, torch.tensor([sigma * 1000.0, 300.0]), enc, mask, [],
                                      audio_states=audio, return_audio=True)
            assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        # the placeholder audio rows: the same draw as the forward's (each takes the next seed)
        seed = model.audio_noise_seed
        want = model(clip, 500.0, enc, None)
        model.audio_noise_seed = seed
        assert torch.equal(K.forward_keyframes(model, clip, 500.0, enc, None, []), want)


def test_keyframes_with_a_padded_batch_are_each_sample_alone():
    model = tiny()
    clip, enc, audio, first, _ = inputs(batch=2)
    mask = torch.ones(2, enc.shape[1], dtype=torch.bool)
    mask[1, 5:] = False
    kf = [(0, K.condition_rows(first, 2))]
    with torch.no_grad():
        both = K.forward_keyframes(model, clip, torch.tensor([700.0, 200.0]), enc, mask, kf, audio_states=audio)
        alone = K.forward_keyframes(model, clip[1:], 200.0, enc[1:, :5], None, kf, audio_states=audio[1:])
    assert torch.allclose(both[1:], alone, atol=1e-5, rtol=1e-4)


def test_condition_rows_follow_comfyuis_noise_rule():
    z = torch.randn(1, 24, H, W)
    rows = K.condition_rows(z, 11)
    noise = torch.randn(rows.shape, generator=torch.Generator("cpu").manual_seed(11))
    assert torch.equal(rows, 0.999 * patchify(z)[0] + (1.0 - 0.999) * noise)
    assert torch.equal(K.condition_rows(z, 11), rows)  # every keyframe restarts the same seed
    assert torch.equal(K.condition_rows(z, 3, aug=1.0), patchify(z)[0])
    with pytest.raises(ValueError, match=r"\[1, C, h, w\]"):
        K.condition_rows(z[0], 1)


def test_bad_keyframes_are_refused():
    model = tiny()
    clip, enc, audio, first, _ = inputs()
    rows = K.condition_rows(first, 0)
    with pytest.raises(ValueError, match="pixel frame 22"):
        K.forward_keyframes(model, clip, 500.0, enc, None, [(22, rows)], audio_states=audio)
    with pytest.raises(ValueError, match="clip's grid"):
        K.forward_keyframes(model, clip, 500.0, enc, None, [(0, rows[:2])], audio_states=audio)
    with pytest.raises(ValueError, match="condition a clip"):
        K.forward_keyframes(model, clip[:, :, 0], 500.0, enc, None, [(0, rows)])


def test_keyframe_renders_never_recompile_the_training_graphs():
    import torch._dynamo as dynamo
    from torch._dynamo.testing import CompileCounter

    dynamo.reset()
    model = tiny(std=0.1)
    clip, enc, audio, first, last = inputs()
    kf = [(0, K.condition_rows(first, 0)), (21, K.condition_rows(last, 0))]
    eager = K.forward_keyframes(model, clip, 400.0, enc, None, kf, audio_states=audio)
    counter = CompileCounter()
    for block in model.blocks:
        block.compile(backend=counter)  # what the trainer does (trainer.compile: block.compile)
    model.train()

    def train():
        model(clip, 600.0, enc, None, audio_states=audio).pow(2).mean().backward()

    train()
    base = counter.frame_count
    assert base >= 1
    train()
    assert counter.frame_count == base
    with torch.no_grad():
        model(clip, 600.0, enc, None, audio_states=audio)  # a plain clip sample: its own no-grad graph
    settled = counter.frame_count
    got = K.forward_keyframes(model, clip, 400.0, enc, None, kf, audio_states=audio)
    assert counter.frame_count == settled  # the keyframe path never enters a compiled block...
    assert torch.equal(got, eager)  # ...and gives the eager numbers
    train()
    with torch.no_grad():
        model(clip, 600.0, enc, None, audio_states=audio)
    assert counter.frame_count == settled  # the training and sample graphs are the ones from before
    dynamo.reset()


def test_block_hooks_fire_around_each_block_and_block_swap_works():
    from rulztrainer.blockswap import BlockSwap

    model = tiny()
    clip, enc, audio, first, _ = inputs()
    kf = [(0, K.condition_rows(first, 0))]
    want = K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio)
    calls = []
    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(lambda m, a, i=i: calls.append(("pre", i))))
        handles.append(block.register_forward_hook(lambda m, a, o, i=i: calls.append(("post", i))))
    got = K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio)
    assert calls == [("pre", 0), ("post", 0), ("pre", 1), ("post", 1)] and torch.equal(got, want)
    for h in handles:
        h.remove()
    swap = BlockSwap(model, [0, 1], "cpu", prefetch=False, pin=False)  # the trainer's hooks, on the CPU
    try:
        got = K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio)
        assert torch.equal(got, want)
        assert swap.last == 1 and not swap.installed  # each block's weights went in and were let go again
    finally:
        swap.remove()


def test_model_split_hand_off_matches():
    from rulztrainer.multigpu import split_model

    model = tiny()
    clip, enc, audio, first, _ = inputs()
    kf = [(0, K.condition_rows(first, 0))]
    want = K.forward_keyframes(model, clip, 300.0, enc, None, kf, audio_states=audio)
    split_model(model, ["cpu", "cpu"])  # same device twice: exercises the hand-off path
    assert torch.equal(K.forward_keyframes(model, clip, 300.0, enc, None, kf, audio_states=audio), want)


# ---------------------------------------------------------------- sampler and arch
def test_sampler_without_keyframes_is_the_plain_sampler_and_with_them_differs():
    model = tiny(std=0.1)
    g = torch.Generator().manual_seed(1)
    enc, mask = torch.randn(1, 6, 40, generator=g), torch.ones(1, 6, dtype=torch.bool)
    kw = dict(width=96, height=64, steps=3, seed=4, device="cpu", frames=22)
    plain = S.sample(model, enc, mask, None, None, **kw)
    assert torch.equal(K.sample_keyframes(model, enc, mask, None, None, keyframes=[], **kw), plain)
    z = torch.randn(1, 24, 4, 6, generator=g)
    first = K.sample_keyframes(model, enc, mask, None, None, keyframes=[(0, z)], **kw)
    assert first.shape == plain.shape and not torch.equal(first, plain)
    # -1 is the clip's last pixel frame
    assert torch.equal(K.sample_keyframes(model, enc, mask, None, None, keyframes=[(-1, z)], **kw),
                       K.sample_keyframes(model, enc, mask, None, None, keyframes=[(21, z)], **kw))
    with pytest.raises(ValueError, match="clip's grid"):
        K.sample_keyframes(model, enc, mask, None, None, keyframes=[(0, z[..., :2])], **kw)
    with pytest.raises(ValueError, match="clip samples only"):
        K.sample_keyframes(model, enc, mask, None, None, keyframes=[(0, z)], **{**kw, "frames": 1})


def test_arch_sends_keyframes_to_their_own_sampler(monkeypatch):
    from rulztrainer.h3 import sampler

    seen = {}
    monkeypatch.setattr(sampler, "sample", lambda *a, **kw: seen.setdefault("plain", kw))
    monkeypatch.setattr(K, "sample_keyframes", lambda *a, **kw: seen.setdefault("keyframes", kw))
    arch = archs.get_arch(TrainConfig(model_path="MiniMaxAI/MiniMax-H3"))
    assert arch.keyframe_samples is True
    arch.sample(None, None, None, None, None, width=64, height=64)
    arch.sample(None, None, None, None, None, width=64, height=64, keyframes=None)
    assert "keyframes" not in seen and "keyframes" not in seen["plain"]
    arch.sample(None, None, None, None, None, width=64, height=64, keyframes=[(0, "z")])
    assert seen["keyframes"]["keyframes"] == [(0, "z")]
    for name in ("p_h3_image", "minimax_h3_image"):
        assert archs.get_arch(TrainConfig(model_arch=name)).keyframe_samples is False


# ---------------------------------------------------------------- settings
def test_settings_are_off_by_default_and_checked():
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3")
    assert cfg.sample_start_images == [] and cfg.sample_end_images == []
    cfg.validate_h3_keyframes()
    ok = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_start_images=["a.png"],
                     sample_end_images=["b.png"])
    ok.validate_h3_keyframes()
    assert TrainConfig.from_dict(ok.to_dict()).sample_end_images == ["b.png"]
    with pytest.raises(ValueError, match="needs sample_start_images"):
        TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39,
                    sample_end_images=["b.png"]).validate_h3_keyframes()
    assert ok.h3_keyframes_on()
    assert not TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39).h3_keyframes_on()


@pytest.mark.parametrize("kw, why", [
    (dict(model_path="MiniMaxAI/MiniMax-H3"), "sample_frames is 1"),
    (dict(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39), "Ref2VA base"),
    (dict(model_path="MiniMaxAI/MiniMax-H3", model_source="files", sample_frames=39,
          transformer_file="/m/minimax_h3_ref2va_bf16.safetensors"), "Ref2VA base"),
])
def test_left_over_start_pictures_are_ignored_with_a_warning(kw, why, caplog, tmp_path):
    """An older H3 config may carry sample_start_images (e.g. left from Wan I2V): it runs as before, text-only."""
    cfg = TrainConfig(sample_start_images=[str(tmp_path / "gone.png")], **kw)
    with caplog.at_level("WARNING", logger="rulztrainer"):
        cfg.validate_h3_keyframes()
    assert any("ignored" in r.message and why in r.message for r in caplog.records)
    assert not cfg.h3_keyframes_on() and why in cfg.h3_keyframes_ignored()
    tr = _shell_trainer(cfg, tmp_path)
    tr._setup_keyframe_images(cfg)  # (the missing file is not even looked at)
    assert tr.keyframe_starts == [] and tr.keyframe_ends == []


def test_end_pictures_left_over_on_another_family_are_ignored(caplog):
    cfg = TrainConfig(model_arch="wan22_14b_i2v", sample_start_images=["a.png"], sample_end_images=["b.png"])
    with caplog.at_level("WARNING", logger="rulztrainer"):
        cfg.validate_h3_keyframes()
    assert any("sample_end_images are ignored" in r.message and "wan22_14b_i2v" in r.message for r in caplog.records)
    assert not cfg.h3_keyframes_on()


def test_start_pictures_left_over_on_another_family_are_ignored(caplog):
    cfg = TrainConfig(model_arch="krea2", sample_start_images=["a.png"])
    with caplog.at_level("WARNING", logger="rulztrainer"):
        cfg.validate_h3_keyframes()
    assert any("sample_start_images are ignored" in r.message and "krea2" in r.message for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING", logger="rulztrainer"):  # Wan I2V's own start pictures: no warning
        TrainConfig(model_arch="wan22_14b_i2v", sample_start_images=["a.png"]).validate_h3_keyframes()
    assert not [r for r in caplog.records if "ignored" in r.message]


def test_a_clip_sample_after_a_tapped_still_step_runs(tmp_path):
    """Alignment taps (attn_localize) leave each attention's still grid set after a still step; a clip forward after
    it (a plain clip sample, a keyframe clip sample) must not read that grid (it crashed in unflatten before)."""
    from rulztrainer import alignment as A

    model = tiny(std=0.1)
    clip, enc, audio, first, _ = inputs()
    kf = [(0, K.condition_rows(first, 0))]
    with torch.no_grad():
        want_plain = model(clip, 500.0, enc, None, audio_states=audio)
        want_kf = K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio)
    taps = A.Taps([0], [1])
    model._rz_taps = taps
    A.attention_module(model.layers[1])._rz_tap = A.AttnTap(taps, 1)
    still = torch.randn(1, 24, 4, 6)
    taps.begin([[0]])  # a still training step with the taps armed: they record, the grid is set
    model(still, 600.0, enc, None).pow(2).mean().backward()
    taps.stop()
    assert taps.attn and model.layers[1].attn.rz_grid is not None
    with torch.no_grad():
        assert torch.equal(model(clip, 500.0, enc, None, audio_states=audio), want_plain)
        assert torch.equal(K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio), want_kf)
        model(still, 600.0, enc, None)  # and a still after them still reads its grid


def test_the_base_is_the_model_the_samples_render():
    def base(**kw):
        return TrainConfig(model_path=kw.pop("model_path", "MiniMaxAI/MiniMax-H3"), **kw).h3_fl2va_base()

    assert base() and not base(model_path="MiniMaxAI/MiniMax-H3#ref2va")
    # a Ref2VA training run whose samples render an FL2VA sampling model, and the other way round
    assert base(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_model_path="/m/minimax_h3_fl2va_bf16.safetensors")
    assert base(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_model_path="MiniMaxAI/MiniMax-H3")
    assert not base(sample_model_path="/m/minimax_h3_ref2va_int8_convrot.safetensors")
    assert not base(sample_model_path="MiniMaxAI/MiniMax-H3#ref2va")
    # single files: the diffusion model file decides; without one, model_path (the file downloaded for it)
    assert not base(model_source="files", transformer_file="/m/minimax_h3_ref2va_bf16.safetensors")
    assert base(model_path="MiniMaxAI/MiniMax-H3#ref2va", model_source="files",
                transformer_file="/m/minimax_h3_fl2va_bf16.safetensors")
    assert not base(model_path="MiniMaxAI/MiniMax-H3#ref2va", model_source="files")
    # a fine-tune's samples render the fine-tuned model (the trainer drops sample_model_path)
    assert not base(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_model_path="MiniMaxAI/MiniMax-H3",
                    finetune=True)
    on = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_model_path="MiniMaxAI/MiniMax-H3",
                     sample_frames=39, sample_start_images=["a.png"])
    on.validate_h3_keyframes()
    assert on.h3_keyframes_on()


def test_webui_visibility_follows_the_sampling_model():
    import webui

    assert webui.h3_keyframes_visible("MiniMax-H3-Ref2VA", sample_model_path="MiniMaxAI/MiniMax-H3") is True
    assert webui.h3_keyframes_visible("MiniMax-H3-FL2VA",
                                      sample_model_path="/m/minimax_h3_ref2va_bf16.safetensors") is False
    assert webui.h3_keyframes_visible("MiniMax-H3-FL2VA", transformer_file="/m/minimax_h3_ref2va_bf16.safetensors",
                                      files=True) is False
    assert webui.sample_start_images_visible("MiniMax-H3-Ref2VA", sample_model_path="MiniMaxAI/MiniMax-H3") is True
    box = type("Box", (), {})
    w = {"sample_model_path": box(), "model_source": box(), "transformer_file": box()}
    w["sample_model_path"].value, w["model_source"].value, w["transformer_file"].value = \
        "MiniMaxAI/MiniMax-H3", webui.FILE_SOURCE, "/m/x.safetensors"
    assert webui.form_keyframe_args(w) == {"sample_model_path": "MiniMaxAI/MiniMax-H3",
                                           "transformer_file": "/m/x.safetensors", "files": True, "finetune": False}
    assert webui.form_keyframe_args({}) == {"sample_model_path": "", "transformer_file": "", "files": False,
                                            "finetune": False}
    # a fine-tune renders the fine-tuned model: its sampling model does not count
    ref_file = "/m/minimax_h3_ref2va_bf16.safetensors"
    assert webui.h3_keyframes_visible("MiniMax-H3-FL2VA", sample_model_path=ref_file, finetune=True) is True
    assert webui.h3_keyframes_visible("MiniMax-H3-Ref2VA", sample_model_path="MiniMaxAI/MiniMax-H3",
                                      finetune=True) is False
    # a Custom single-file Ref2VA run, and other models: no start pictures (Wan I2V keeps its own)
    assert webui.sample_start_images_visible(webui.CUSTOM, "MiniMaxAI/MiniMax-H3", transformer_file=ref_file,
                                             files=True) is False
    assert webui.sample_start_images_visible(webui.CUSTOM, "MiniMaxAI/MiniMax-H3", transformer_file=ref_file,
                                             files=False) is True  # (a kept file of the hf source does not count)
    # the Wan I2V experts' files name no family: the preset decides, as everywhere in the form
    assert webui.sample_start_images_visible("Wan 2.2 I2V-A14B", transformer_file="/m/high.safetensors", files=True)
    assert webui.sample_start_images_visible("Wan 2.2 T2V-A14B") is False


def test_settings_refuse_only_what_never_worked():
    with pytest.raises(ValueError, match="list of picture paths"):
        TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_end_images="b.png").validate_h3_keyframes()
    # Wan's start pictures stay Wan's: no H3 rule touches them
    TrainConfig(model_arch="wan22_14b_i2v", sample_start_images=["a.png"]).validate_h3_keyframes()
    assert TrainConfig(model_path="MiniMaxAI/MiniMax-H3").h3_fl2va_base()


def _shell_trainer(cfg, tmp_path):
    from rulztrainer.trainer import Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.arch, tr.job_dir, tr.race, tr.edit_pairs = cfg, archs.get_arch(cfg), tmp_path, None, []
    tr.start_images = []
    return tr


def test_trainer_puts_the_pictures_on_the_sample_clips_only(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for p in (a, b):
        p.write_bytes(b"x")
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_prompts=["one", "two"],
                      sample_start_images=[str(a)], sample_end_images=[str(b)])
    tr = _shell_trainer(cfg, tmp_path)
    tr._setup_keyframe_images(cfg)
    assert tr.keyframe_starts == [str(a)] and tr.keyframe_ends == [str(b)]
    jobs = tr._sample_jobs(10)
    assert [(j.frames, j.start_image, j.end_image) for j in jobs] == [(39, str(a), str(b))] * 2
    # off: nothing set, the jobs as before
    off = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_prompts=["one"])
    tr = _shell_trainer(off, tmp_path)
    tr._setup_keyframe_images(off)
    assert tr.keyframe_starts == [] and [(j.start_image, j.end_image) for j in tr._sample_jobs(10)] == [("", "")]
    assert tr._keyframe_render_kwargs(None, tr._sample_jobs(10)[0]) == {}
    # a missing picture stops the run at setup
    cfg.sample_start_images = [str(tmp_path / "gone.png")]
    with pytest.raises(ValueError, match="not found"):
        _shell_trainer(cfg, tmp_path)._setup_keyframe_images(cfg)


def test_trainer_encodes_each_picture_once_at_the_render_size(tmp_path, monkeypatch):
    from rulztrainer.trainer import RenderJob

    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for p in (a, b):
        p.write_bytes(b"x")
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_start_images=[str(a)])
    tr = _shell_trainer(cfg, tmp_path)
    calls = []
    monkeypatch.setattr(tr.arch, "encode_keyframe", lambda vae, path, w, h: calls.append((path, w, h)) or path)
    job = RenderJob("p", 768, 512, 8, 1.0, 1, tmp_path / "o.png", "s", frames=39, start_image=str(a),
                    end_image=str(b))
    slot = type("Slot", (), {"vae": "vae"})()
    assert tr._keyframe_render_kwargs(slot, job) == {"keyframes": [(0, str(a)), (-1, str(b))]}
    tr._keyframe_render_kwargs(slot, job)
    assert calls == [(str(a), 768, 512), (str(b), 768, 512)]
    still = RenderJob("p", 768, 512, 8, 1.0, 1, tmp_path / "o.png", "s", frames=1, start_image=str(a))
    assert tr._keyframe_render_kwargs(slot, still) == {}


def test_encode_keyframe_crops_to_the_rounded_size(tmp_path):
    from PIL import Image

    path = tmp_path / "p.png"
    Image.new("RGB", (300, 200), (200, 10, 10)).save(path)
    seen = {}

    class Arch:
        def encode_images(self, vae, images):
            seen["images"] = images
            return torch.zeros(1, 24, images.shape[2] // 16, images.shape[3] // 16)

    z = K.encode_keyframe(Arch(), None, path, 100, 70)  # rounded down to whole 32 px: 96 x 64
    assert z.shape == (1, 24, 4, 6) and seen["images"].shape == (1, 3, 64, 96)
    px = seen["images"][0, :, 0, 0]
    assert torch.allclose(px, torch.tensor([200, 10, 10]) / 127.5 - 1.0, atol=1e-6)


def test_webui_shows_the_fields_for_the_fl2va_base_only():
    import webui

    assert webui.h3_keyframes_visible("MiniMax-H3-FL2VA") is True
    assert webui.h3_keyframes_visible("MiniMax-H3-Ref2VA") is False
    assert webui.h3_keyframes_visible(webui.CUSTOM, "MiniMaxAI/MiniMax-H3") is True
    assert webui.sample_start_images_visible("MiniMax-H3-FL2VA") is True
    assert webui.sample_start_images_visible("MiniMax-H3-Ref2VA") is False
    assert webui.sample_start_images_visible("Wan 2.2 I2V-A14B") is True
    assert webui.h3_keyframes_visible("Wan 2.2 I2V-A14B") is False


def _form(loaded):
    import webui

    class Box:
        def __init__(self, value=None):
            self.value = value

    class DatasetBox(Box):
        selected: list = []

    keys = set(loaded.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect",
                                    "sample_mp", "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = DatasetBox()
    f.set_quant_options = lambda *a: None
    f.from_config(loaded)
    f.w["datasets"].value = loaded.datasets
    return f


def test_webui_form_round_trip_keeps_the_pictures_where_they_act():
    import webui

    loaded = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_start_images=["/d/a.png"],
                         sample_end_images=["/d/b.png", "/d/c.png"], datasets=[{"path": "a"}])
    f = _form(loaded)
    assert f.w["sample_end_images"].value == "/d/b.png\n/d/c.png"
    out = f.to_config()
    assert out.sample_start_images == ["/d/a.png"] and out.sample_end_images == ["/d/b.png", "/d/c.png"]
    # switched to the Ref2VA base, or to another model: the hidden pictures are dropped instead of refusing the start
    f.w["model_preset"].value = "MiniMax-H3-Ref2VA"
    out = f.to_config()
    assert out.sample_start_images == [] and out.sample_end_images == []
    out.validate_h3_keyframes()
    f.w["sample_model_path"].value = "MiniMaxAI/MiniMax-H3"  # ...unless its samples render the FL2VA model
    out = f.to_config()
    assert out.sample_start_images == ["/d/a.png"] and out.h3_keyframes_on()
    f.w["finetune"].value = True  # ...but not on a fine-tune, which renders the fine-tuned Ref2VA model
    assert f.to_config().sample_start_images == []
    f.w["finetune"].value = False
    f.w["sample_model_path"].value = ""
    f.w["model_preset"].value = "Wan 2.2 I2V-A14B"
    out = f.to_config()
    assert out.sample_start_images == ["/d/a.png"] and out.sample_end_images == []  # (Wan's own start pictures)
    assert webui.h3_keyframes_visible("Wan 2.2 I2V-A14B") is False
    f.w["model_preset"].value = "Wan 2.2 T2V-A14B"  # a model that reads no start pictures: dropped as hidden
    assert f.to_config().sample_start_images == []


def test_keyframes_in_bf16_follow_fp32():
    model = tiny(std=0.1)
    clip, enc, audio, first, last = inputs()
    kf = [(0, K.condition_rows(first, 0)), (21, K.condition_rows(last, 0))]
    want = K.forward_keyframes(model, clip, 500.0, enc, None, kf, audio_states=audio)
    m16 = model.to(torch.bfloat16)
    got = K.forward_keyframes(m16, clip.to(torch.bfloat16), 500.0, enc.to(torch.bfloat16), None, kf,
                              audio_states=audio)
    assert got.dtype == torch.float32 and torch.isfinite(got).all()
    assert (got - want).abs().max() < 0.05 * want.abs().max()


def test_check_script_imports_quietly(capsys, tmp_path):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_h3_keyframes.py"
    spec = importlib.util.spec_from_file_location("check_h3_keyframes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # nothing may run at import: no model, no GPU, no argument parsing
    assert capsys.readouterr().out == ""
    import numpy as np

    a = np.full((8, 8, 3), 100, dtype=np.uint8)
    assert mod.psnr(a, a) == float("inf")
    assert mod.psnr(a, np.full_like(a, 110)) == pytest.approx(28.1308, abs=1e-3)
    assert mod.lora_arg("C:\\l\\x.safetensors:0.5") == ("C:\\l\\x.safetensors", 0.5)
    assert mod.lora_arg("C:\\l\\x.safetensors") == ("C:\\l\\x.safetensors", 1.0)
    args = mod.parse_args(["m.safetensors", "--start", "a.png", "--prompt", "x", "--end", "b.png"])
    cfg = mod.build_config(args)
    assert cfg.arch_name() == "minimax_h3" and cfg.sample_start_images == ["a.png"]
    assert cfg.sample_end_images == ["b.png"] and cfg.sample_frames == 39 and cfg.transformer_file == "m.safetensors"
    assert mod.build_config(mod.parse_args(["m.safetensors", "--start", "a.png", "--prompt", "x", "--frames",
                                            "30"])).sample_frames == 39  # one value: snapped once, 17n + 5
    for bad, why in ((["m.safetensors", "--frames", "1"], "above 1"),
                     (["m.safetensors", "--model-path", "MiniMaxAI/MiniMax-H3"], "not both"),
                     (["--model-path", "MiniMaxAI/MiniMax-H3#ref2va"], "Ref2VA")):
        with pytest.raises(SystemExit, match=why):
            mod.build_config(mod.parse_args(bad + ["--start", "a.png", "--prompt", "x"]))
    # --model-path over a single-file run's config: the folder / repo is the model
    import json

    conf = tmp_path / "run.json"
    conf.write_text(json.dumps({"model_source": "files", "transformer_file": "/m/old.safetensors"}), "utf-8")
    cfg = mod.build_config(mod.parse_args(["--config", str(conf), "--model-path", "MiniMaxAI/MiniMax-H3",
                                           "--start", "a.png", "--prompt", "x"]))
    assert (cfg.model_source, cfg.transformer_file, cfg.model_path) == ("hf", "", "MiniMaxAI/MiniMax-H3")
    src = path.read_text("utf-8")  # the extra LoRAs are switched on before rendering (else they do nothing)
    assert src.index("set_extras_enabled(model, True)") > src.index("attach_extra_lora")
