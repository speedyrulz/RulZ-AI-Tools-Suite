import copy
import json
import re
from pathlib import Path

import pytest
import torch
from torch import nn

from rulztrainer.ltx2.model import LtxTransformer
from rulztrainer.ltx2.single_file import config_from_metadata, diffusers_name, lora_key, orig_name, split_all_in_one

torch.set_num_threads(1)

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'ltx23_headers.json').read_text(encoding='utf-8'))
DEV = FIXTURE['ltx-2.3-22b-dev.safetensors']
TINY = dict(num_attention_heads=2, attention_head_dim=8, in_channels=16, out_channels=16, num_layers=2,
            cross_attention_dim=16, audio_num_attention_heads=2, audio_attention_head_dim=4, audio_in_channels=8,
            audio_out_channels=8, audio_cross_attention_dim=8)
AUDIO_ONLY = re.compile(r'(^|\.)(audio_|av_ca_|video_to_audio_attn|audio_to_video_attn|scale_shift_table_a2v_ca_)')


@pytest.fixture(scope='module')
def models():
    from diffusers import LTX2VideoTransformer3DModel
    torch.manual_seed(7)
    ref = LTX2VideoTransformer3DModel(
        in_channels=16, out_channels=16, num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16,
        audio_in_channels=8, audio_out_channels=8, audio_num_attention_heads=2, audio_attention_head_dim=4,
        audio_cross_attention_dim=8, num_layers=2, gated_attn=True, cross_attn_mod=True, audio_gated_attn=True,
        audio_cross_attn_mod=True, rope_type='split', use_prompt_embeddings=False).eval()
    with torch.no_grad():  # move every weight off its default (unit norms, zero biases) so each one matters
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    model = LtxTransformer(**TINY).eval()
    model.load_state_dict({orig_name(k): v for k, v in ref.state_dict().items()}, strict=True)
    return ref, model


def inputs(frames, height, width, audio_frames=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(2, 16, frames, height, width, generator=g)
    audio = torch.randn(2, audio_frames, 8, generator=g)
    text = torch.randn(2, 6, 16, generator=g)
    atext = torch.randn(2, 6, 8, generator=g)
    mask = torch.arange(6)[None] < torch.tensor([4, 6])[:, None]
    t = torch.tensor([150., 820.])
    return video, audio, text, atext, mask, t


def reference(ref, video, audio, text, atext, mask, t, fps, isolate=False):
    b, c, f, h, w = video.shape
    with torch.no_grad():
        v, a = ref(hidden_states=video.flatten(2).transpose(1, 2), audio_hidden_states=audio,
                   encoder_hidden_states=text, audio_encoder_hidden_states=atext, timestep=t, sigma=t,
                   encoder_attention_mask=mask.float(), audio_encoder_attention_mask=mask.float(), num_frames=f,
                   height=h, width=w, fps=fps, audio_num_frames=audio.shape[1], use_cross_timestep=True,
                   isolate_modalities=isolate, return_dict=False)
    return v.reshape(b, f, h, w, c).permute(0, 4, 1, 2, 3), a


@pytest.mark.parametrize('frames,height,width,fps', [(3, 4, 5, 24.0), (1, 4, 4, 24.0), (2, 3, 7, 25.0)])
def test_parity_with_audio(models, frames, height, width, fps):
    ref, model = models
    video, audio, text, atext, mask, t = inputs(frames, height, width)
    with torch.no_grad():
        got_v, got_a = model(video, t, text, mask, audio=audio, audio_embeds=atext, fps=fps)
    want_v, want_a = reference(ref, video, audio, text, atext, mask, t, fps)
    print(f'parity {frames}x{height}x{width} fps {fps}: video {(got_v - want_v).abs().max():.2e}, '
          f'audio {(got_a - want_a).abs().max():.2e}')
    assert (got_v - want_v).abs().max() < 1e-5
    assert (got_a - want_a).abs().max() < 1e-5
    if frames == 1:  # a still given as [B, C, H, W]
        with torch.no_grad():
            still, _ = model(video.squeeze(2), t, text, mask, audio=audio, audio_embeds=atext, fps=fps)
        assert torch.equal(still, got_v.squeeze(2))


@pytest.mark.parametrize('frames,height,width', [(3, 4, 5), (1, 3, 3)])
def test_no_audio(models, frames, height, width):
    """audio=None: the video stream alone, as ltx-core runs it when the audio modality is absent; equal to diffusers'
    video output with the cross-modal attention switched off (isolate_modalities), and not to the joint output."""
    ref, model = models
    video, audio, text, atext, mask, t = inputs(frames, height, width)
    with torch.no_grad():
        alone = model(video, t, text, mask)
        joint, _ = model(video, t, text, mask, audio=audio, audio_embeds=atext)
        pair = model(video, t, text, mask, return_audio=True)
    want, _ = reference(ref, video, audio, text, atext, mask, t, 24.0, isolate=True)
    print(f'no audio {frames}x{height}x{width}: {(alone - want).abs().max():.2e}')
    assert isinstance(alone, torch.Tensor) and alone.shape == video.shape
    assert (alone - want).abs().max() < 1e-5
    assert (alone - joint).abs().max() > 1e-3  # the a2v path matters
    assert pair[1] is None and torch.equal(pair[0], alone)


def test_no_audio_gradients():
    torch.manual_seed(3)
    model = LtxTransformer(**TINY).train()
    video, audio, text, atext, mask, t = inputs(2, 3, 4)
    model(video, t, text, mask).square().mean().backward()
    for name, p in model.named_parameters():
        if AUDIO_ONLY.search(name):
            assert p.grad is None, name
        else:
            assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_audio_changes_with_text_mask(models):
    _, model = models
    video, audio, text, atext, mask, t = inputs(2, 3, 3)
    with torch.no_grad():
        a = model(video, t, text, mask, audio=audio, audio_embeds=atext)
        text2, atext2 = text.clone(), atext.clone()
        text2[0, 4:] += 5  # padded tokens of sample 0: masked out, no effect
        atext2[0, 4:] -= 5
        b = model(video, t, text2, mask, audio=audio, audio_embeds=atext2)
        c = model(video, t, text2, mask.float(), audio=audio, audio_embeds=atext2)  # a 0 / 1 float mask
    for x, y, z in zip(a, b, c):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=0)
        torch.testing.assert_close(x, z, atol=1e-6, rtol=0)


@pytest.mark.parametrize('with_audio', [False, True])
def test_checkpoint(models, with_audio):
    _, base = models
    model, other = copy.deepcopy(base).train(), copy.deepcopy(base).train()
    other.gradient_checkpointing = True
    video, audio, text, atext, mask, t = inputs(2, 3, 4)
    kw = dict(audio=audio, audio_embeds=atext) if with_audio else {}
    a, b = model(video, t, text, mask, **kw), other(video, t, text, mask, **kw)
    loss = (lambda r: r[0].square().mean() + r[1].square().mean()) if with_audio else (lambda r: r.square().mean())
    loss(a).backward()
    loss(b).backward()
    for p, q in zip(model.parameters(), other.parameters()):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


def test_block_convention():
    model = LtxTransformer(**TINY)
    assert isinstance(model.transformer_blocks, nn.ModuleList) and model.layers is model.transformer_blocks
    block = model.transformer_blocks[0]
    seen = []
    block.register_forward_hook(lambda m, args, out: seen.append((len(args), type(out))))
    video, audio, text, atext, mask, t = inputs(1, 2, 2)
    model(video, t, text, mask, audio=audio, audio_embeds=atext)
    assert seen == [(5, tuple)]


def test_taps_mark_non_image_layers():
    from rulztrainer.alignment import Taps
    model = LtxTransformer(**TINY)
    model._rz_taps = taps = Taps()
    taps.begin([[0], [0]])
    video, audio, text, atext, mask, t = inputs(1, 2, 2)
    model(video, t, text, mask)
    assert taps.layout is None  # no token layout: the face tap and region gains stay off
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            text_input = AUDIO_ONLY.search(name) or re.search(r'attn2\.to_[kv]$', name)
            assert bool(getattr(m, 'rz_text_input', False)) == bool(text_input), name


def full_keys():
    """The fixture's transformer tensors with block 0 repeated for blocks 0..47."""
    t = split_all_in_one(DEV['tensors'])['transformer']
    out = {}
    for k, (dtype, shape) in t.items():
        if k.startswith('transformer_blocks.0.'):
            for i in range(48):
                out[k.replace('transformer_blocks.0.', f'transformer_blocks.{i}.', 1)] = tuple(shape)
        else:
            out[k] = tuple(shape)
    return out


def test_checkpoint_keys():
    config = config_from_metadata(DEV)
    with torch.device('meta'):
        model = LtxTransformer.from_config(config)
    params = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    want = full_keys()
    assert set(params) == set(want)
    assert {k for k in params if params[k] != want[k]} == set()
    n_connector = sum(1 for k in DEV['tensors'] if k.startswith('model.diffusion_model.')) - \
        sum(1 for k in split_all_in_one(DEV['tensors'])['transformer'])
    assert len(want) + n_connector < DEV['n_tensors_full']
    # every transformer key goes to diffusers' names and back
    assert all(orig_name(diffusers_name(k)) == k for k in want)


def test_lora_names():
    with torch.device('meta'):
        model = LtxTransformer.from_config(config_from_metadata(DEV))
    linears = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    file_keys = set(DEV['tensors'])
    blocks0 = [n for n in linears if not n.startswith('transformer_blocks.') or n.startswith('transformer_blocks.0.')]
    for name in blocks0:
        assert f'model.{lora_key(name)}.weight' in file_keys, name
    lora = FIXTURE['ltx-2.3-22b-distilled-lora-384.safetensors']['tensors']
    ours = {lora_key(n) + suffix for n in linears for suffix in ('.lora_A.weight', '.lora_B.weight')}
    assert set(lora) <= ours


@pytest.mark.parametrize('change', [dict(rope_type='interleaved'), dict(apply_gated_attention=False),
                                    dict(use_prompt_adaln_single=False), dict(ff_bias=False)])
def test_refuses_other_configs(change):
    config = {**config_from_metadata(DEV), **change}
    with pytest.raises(ValueError):
        with torch.device('meta'):
            LtxTransformer.from_config(config)
