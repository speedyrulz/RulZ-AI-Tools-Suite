"""MiniMax H3 Ref2VA clip samples on reference pictures without model weights (rulztrainer/h3/reference.py and the
refs / text_tags of rulztrainer/h3/keyframes.py), against diffusers 0.40's ref2va blocks as the oracle:

  - DiT: forward_keyframes with two references of other aspects than the clip against MiniMaxH3Transformer3DModel on
    the pipeline's own layout (MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence, build_row_timesteps),
    tiny random config, fp32; negative controls (text tags all text, the clock not moved on by the pictures, the
    pictures on the clip's grid);
  - text encoder: the presentation (diffusers' _build_presentation), the picture patches (transformers'
    Qwen2VLImageProcessorFast with H3's processor settings), the multimodal rotary positions and DeepStack splice
    (diffusers' get_qwen3vl_prompt_embeds on a tiny random Qwen3VLForConditionalGeneration), with negative controls;
  - the settings, the trainer's jobs and cache, the WebUI and the check script."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.h3 import keyframes as K  # noqa: E402
from rulztrainer.h3 import reference as R  # noqa: E402
from rulztrainer.h3.model import (AUDIO_TAG, TEXT_TAG, VIDEO_TAG, MiniMaxH3Transformer, audio_sigma,  # noqa: E402
                                  unpatchify)

TINY = dict(hidden_size=48, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
            ffn_hidden_size=64, latents_dim=24, audio_latents_dim=32, text_dim=40, timestep_input_dim=256,
            time_embed_hidden_size=56, time_embed_dim=24, rope_inv_freq_len=4)
T, H, W = 7, 4, 6  # the clip: 22 pixel frames, 2 x 3 tokens per latent frame
REF_GRIDS = [(6, 4), (2, 8)]  # two references, neither the clip's aspect nor each other's
TOL = dict(atol=2e-5, rtol=1e-4)


def tiny(seed=0, std=0.2, dtype=torch.float32):
    torch.manual_seed(seed)
    m = MiniMaxH3Transformer(**TINY)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, std)
    m.audio_silence = torch.randn(4, 32, generator=torch.Generator().manual_seed(5))
    return m.to(dtype).eval()


def inputs(seed=3, text=9):
    g = torch.Generator().manual_seed(seed)
    clip = torch.randn(1, 24, T, H, W, generator=g)
    enc = torch.randn(1, text, 40, generator=g)
    n_audio = 2 * MiniMaxH3Transformer(**TINY).audio_frames_for(T)
    audio = torch.randn(1, n_audio, 32, generator=g)
    refs = [torch.randn(1, 24, h, w, generator=g) for h, w in REF_GRIDS]
    return clip, enc, audio, refs


def text_tags(n_text=9):
    tags = torch.full((n_text,), TEXT_TAG)
    tags[2:6] = VIDEO_TAG  # a "<Picture 1>: " label, then a vision block of 4 rows, then the prompt
    return tags


# ---------------------------------------------------------------- diffusers' ref2va layout as the DiT's reference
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


def diffusers_layout(tags, refs, n_audio_latents):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3Ref2VAPrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference

    return MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        tags, [MiniMaxH3ImageReference(image=None) for _ in refs], [z.unsqueeze(2) for z in refs], [],
        num_latent_frames=T, latent_height=H, latent_width=W, num_audio_latents=n_audio_latents,
        patch_size=(1, 2, 2), audio_channels=2, audio_tag=AUDIO_TAG, video_tag=VIDEO_TAG)


def diffusers_call(ref, clip, sigma, enc, audio, refs, rows, tags):
    """diffusers' forward of one ref2va clip: the reference rows (already blended) packed in front of the generated
    video rows as MiniMaxH3Ref2VAPrepareLatentsStep does, at max(t, 0.999). Returns the data-ward velocities."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3SetTimestepsStep,
                                                                       patchify_video_latents)

    n_text = enc.shape[1]
    pos, row_tags, vid_idx, aud_idx, txt_idx, n_cv, n_ca = diffusers_layout(tags, refs, audio.shape[1] // 2)
    t_v = 1.0 - float(sigma)
    t_a = 1.0 - float(audio_sigma(torch.tensor(float(sigma))))
    ts, idx = MiniMaxH3SetTimestepsStep.build_row_timesteps(vid_idx, aud_idx, n_cv, n_ca, n_text, t_v, t_a,
                                                            max(t_v, 0.999), 1.0)
    hidden = torch.cat(list(rows) + [patchify_video_latents(clip, (1, 2, 2))]).unsqueeze(0)
    out = ref(hidden_states=hidden, audio_hidden_states=audio, encoder_hidden_states=enc, timestep=ts,
              timestep_indices=idx, token_tags=row_tags, position_ids=pos.float(), video_indices=vid_idx,
              audio_indices=aud_idx, text_indices=txt_idx, return_dict=False)
    frames = unpatchify(out[0][0, n_cv:].unflatten(0, (T, -1)), 24, H, W)
    return frames.transpose(0, 1).unsqueeze(0), out[1]


def ours_refs(refs, seed=7):
    return [((z.shape[-2], z.shape[-1]), K.condition_rows(z, seed)) for z in refs]


def test_layout_matches_the_ref2va_pipeline():
    pytest.importorskip("diffusers")
    model = MiniMaxH3Transformer(**TINY)
    n_audio = model.audio_frames_for(T)
    _, _, _, refs = inputs()
    for n_text in (9, 1):
        for k in (1, 2):
            pos, row_tags = diffusers_layout(torch.full((n_text,), TEXT_TAG), refs[:k], n_audio)[:2]
            got = K.reference_positions(model, torch.tensor([n_text]), n_text, H, W, T, [], REF_GRIDS[:k])[0]
            assert got.shape == pos.shape
            assert torch.equal(got, pos)
    # the text rows' tags: the vision block's rows are video-tagged rows, the rest of the sequence as the forward's
    pos, row_tags = diffusers_layout(text_tags(), refs, n_audio)[:2]
    assert torch.equal(row_tags[:9], text_tags())
    assert K.text_tag_runs(text_tags(), 9) == [(0, 2, TEXT_TAG), (2, 6, VIDEO_TAG), (6, 9, TEXT_TAG)]
    assert K.text_tag_runs(None, 9) == [(0, 9, TEXT_TAG)]


@pytest.mark.parametrize("sigma", [0.93, 0.4, 0.0004])  # (at 0.0004 the reference rows share the video's time)
def test_reference_forward_matches_diffusers(sigma):
    ours, ref = diffusers_pair()
    clip, enc, audio, refs = inputs()
    tags = text_tags()
    with torch.no_grad():
        plain = ours(clip, sigma * 1000.0, enc, None, audio_states=audio)
        for k in (1, 2):
            rows = ours_refs(refs[:k])
            want, want_audio = diffusers_call(ref, clip, sigma, enc, audio, refs[:k], [r for _, r in rows], tags)
            got, got_audio = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio,
                                                 return_audio=True, refs=rows, text_tags=tags)
            assert torch.allclose(got, -want, **TOL)
            assert torch.allclose(got_audio, -want_audio, **TOL)
            assert (got - plain).abs().max() > 50 * TOL["atol"]
        # tags alone (no picture rows): the text's vision rows at the video tag
        want, _ = diffusers_call(ref, clip, sigma, enc, audio, [], [], tags)
        got = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio, text_tags=tags)
        assert torch.allclose(got, -want, **TOL)


def test_the_reference_comparison_catches_wrong_tags_clock_or_grid(monkeypatch):
    ours, ref = diffusers_pair()
    clip, enc, audio, refs = inputs()
    tags = text_tags()
    rows = ours_refs(refs)
    sigma = 0.6
    with torch.no_grad():
        want, _ = diffusers_call(ref, clip, sigma, enc, audio, refs, [r for _, r in rows], tags)
        good = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio, refs=rows,
                                   text_tags=tags)
        all_text = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio, refs=rows)
        real = K.reference_positions

        def no_clock(model, text_lens, text_len, height, width, frames, indices, grids):
            pos = real(model, text_lens, text_len, height, width, frames, indices, grids)
            n_ref = sum((h // 2) * (w // 2) for h, w in grids)
            pos[:, text_len + n_ref:, 0] -= len(grids)  # the clip starts at L, as if the pictures took no time
            return pos

        monkeypatch.setattr(K, "reference_positions", no_clock)
        stopped = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio, refs=rows,
                                      text_tags=tags)
        monkeypatch.setattr(K, "reference_positions", real)
        # the first picture (6 x 4 cells) laid on the clip's 4 x 6 grid instead of its own (the same row count)
        assert (6 // 2) * (4 // 2) == (H // 2) * (W // 2)
        on_clip_grid = K.forward_keyframes(ours, clip, sigma * 1000.0, enc, None, [], audio_states=audio,
                                           refs=[((H, W), rows[0][1])], text_tags=tags)
        want1, _ = diffusers_call(ref, clip, sigma, enc, audio, refs[:1], [rows[0][1]], tags)
    assert torch.allclose(good, -want, **TOL)
    floor = (good + want).abs().max()
    for wrong in (all_text, stopped):
        assert (wrong + want).abs().max() > 100 * max(float(floor), 1e-7)
    # (the spatial axes move a tiny random model less than time does: still 20 times the agreement)
    assert (on_clip_grid + want1).abs().max() > 20 * max(float(floor), 1e-7)


def test_no_reference_is_the_phase_one_path_bit_for_bit():
    model = tiny()
    clip, enc, audio, refs = inputs()
    kf = [(0, K.condition_rows(refs[0][..., :H, :W] if refs[0].shape[-1] >= W else torch.randn(1, 24, H, W), 1))]
    with torch.no_grad():
        for keyframes in ([], kf):
            a = K.forward_keyframes(model, clip, 500.0, enc, None, keyframes, audio_states=audio)
            b = K.forward_keyframes(model, clip, 500.0, enc, None, keyframes, audio_states=audio, refs=(),
                                    text_tags=None)
            assert torch.equal(a, b)
        # all-text tags are the same numbers as no tags
        c = K.forward_keyframes(model, clip, 500.0, enc, None, [], audio_states=audio,
                                text_tags=torch.full((9,), TEXT_TAG))
        assert torch.equal(c, K.forward_keyframes(model, clip, 500.0, enc, None, [], audio_states=audio))


def test_bad_references_are_refused():
    model = tiny()
    clip, enc, audio, refs = inputs()
    rows = ours_refs(refs)
    with pytest.raises(ValueError, match="not its grid"):
        K.forward_keyframes(model, clip, 500.0, enc, None, [], audio_states=audio, refs=[((4, 4), rows[0][1])])
    with pytest.raises(ValueError, match="whole 32 px"):
        K.forward_keyframes(model, clip, 500.0, enc, None, [], audio_states=audio, refs=[((3, 4), rows[0][1])])
    with pytest.raises(ValueError, match="text_tags has"):
        K.forward_keyframes(model, clip, 500.0, enc, None, [], audio_states=audio, text_tags=text_tags(8))


def test_sampler_with_references_differs_and_its_uncond_pass_is_text_only(monkeypatch):
    model = tiny(std=0.1)
    g = torch.Generator().manual_seed(1)
    enc, mask = torch.randn(1, 9, 40, generator=g), torch.ones(1, 9, dtype=torch.bool)
    neg, nmask = torch.randn(1, 5, 40, generator=g), torch.ones(1, 5, dtype=torch.bool)
    kw = dict(width=96, height=64, steps=2, seed=4, device="cpu", frames=22)
    plain = K.sample_keyframes(model, enc, mask, None, None, keyframes=[], **kw)
    z = [torch.randn(1, 24, h, w, generator=g) for h, w in REF_GRIDS]
    got = K.sample_keyframes(model, enc, mask, None, None, keyframes=[], refs=z, pos_tags=text_tags(), **kw)
    assert got.shape == plain.shape and not torch.equal(got, plain)
    calls = []
    real = K.forward_keyframes

    def spy(m, x, ts, e, msk, kf, **k):
        calls.append((e.shape[1], len(k.get("refs") or ()), k.get("text_tags") is not None))
        return real(m, x, ts, e, msk, kf, **k)

    monkeypatch.setattr(K, "forward_keyframes", spy)
    K.sample_keyframes(model, enc, mask, neg, nmask, keyframes=[], refs=z, pos_tags=text_tags(), cfg=3.0, **kw)
    assert calls == [(9, 2, True), (5, 0, False)] * 2  # cond: the pictures; uncond: the negative text alone


# ---------------------------------------------------------------- the text encoder side
class StubTokenizer:
    """A character tokenizer with Qwen's vision tokens (ids 1-4), enough for the presentation and the tiny models."""
    SPECIAL = {"<|vision_start|>": 1, "<|image_pad|>": 2, "<|vision_end|>": 3, "<|video_pad|>": 4}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(c) % 80) for c in text]}

    def convert_tokens_to_ids(self, token):
        return self.SPECIAL[token]


def tiny_qwen(layers=4, seed=0):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(seed)
    cfg = Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=96, num_hidden_layers=layers, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=96, max_position_embeddings=4096,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": True,
                                          "mrope_section": [4, 2, 2]}, rms_norm_eps=1e-6),
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=64,
                           num_position_embeddings=16, deepstack_visual_indexes=[0, 1, 2], patch_size=16,
                           spatial_merge_size=2, temporal_patch_size=2, in_channels=3),
        image_token_id=2, video_token_id=4, vision_start_token_id=1, vision_end_token_id=3)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    m = Qwen3VLForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    return m


def ours_from(model, layers):
    """The trainer's side of the tiny model: its language model cut to `layers` decoder layers (norm hooked out by
    encode_reference_prompt), and its vision tower."""
    text = copy.deepcopy(model.model.language_model)
    text.layers = text.layers[:layers]
    return text, model.model.visual


class StubProcessor:
    def create_mm_token_type_ids(self, batch):
        return [[1 if t == 2 else 2 if t == 4 else 0 for t in ids] for ids in batch]


def pictures():
    from PIL import Image

    g = torch.Generator().manual_seed(2)
    a = (torch.rand(96, 128, 3, generator=g) * 255).to(torch.uint8).numpy()  # 128 x 96: 4 x 3 merged tokens
    b = (torch.rand(64, 32, 3, generator=g) * 255).to(torch.uint8).numpy()  # 32 x 64: 1 x 2 (upscaled: < 3136 px)
    return [Image.fromarray(a), Image.fromarray(b)]


def test_presentation_matches_diffusers():
    pytest.importorskip("diffusers")
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference

    tok = StubTokenizer()
    for counts in ([12], [12, 6], []):
        refs = [MiniMaxH3ImageReference(image=None) for _ in counts]
        want = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tok, "a cat, then <Picture 1>", refs, counts, [],
                                                                 [], text_tag=TEXT_TAG, video_tag=VIDEO_TAG)
        assert R.presentation(tok, "a cat, then <Picture 1>", counts) == want
    ids, tags = R.presentation(tok, "x" * 50, [3], max_length=10)  # only the prompt is cut
    assert ids.count(2) == 3 and len(ids) == len(R.PICTURE_LABEL.format(1)) + 5 + 10


def test_picture_patches_match_the_hf_processor():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    proc = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3,
                                 image_std=[0.5] * 3, size={"shortest_edge": 3136, "longest_edge": 12845056})
    img = pictures()[0]
    want = proc(images=[img], return_tensors="pt")
    got, grid = R.vision_patches(R.picture_pixels(img))
    assert torch.equal(grid, want["image_grid_thw"])
    assert torch.allclose(got, want["pixel_values"].float(), atol=1e-6, rtol=0)
    assert R.smart_resize(96, 128) == (96, 128)  # a 32-multiple picture is never resized ...
    assert R.smart_resize(64, 32) == (96, 64)  # ... unless under 3136 pixels (ComfyUI's floor)


def test_reference_sizes_follow_comfyuis_match_rule():
    assert R.reference_size(2048, 1536, 768, 512) == (736, 544)  # down to the clip's area (0.354x), aspect kept
    assert R.reference_size(300, 200, 1024, 1024) == (288, 192)  # never up, each side to a multiple of 32
    assert R.reference_size(20, 4000, 512, 512) == (32, 4000)  # at least 32
    assert R.reference_size(3000, 1000, 1344, 768) == (1760, 576)


def test_mrope_and_deepstack_splice_match_diffusers():
    pytest.importorskip("diffusers")
    from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

    # DeepStack adds to the outputs of decoder layers 0-2, and transformers records hidden_states[k] at layer k-1's
    # output before that addition: a 4-layer cut (hidden_states[4] of a 5-layer model) reads all three
    layers = 4
    model = tiny_qwen(layers + 1)
    text, vision = ours_from(model, layers)
    tok = StubTokenizer()
    pics = pictures()
    patches, grids = zip(*(R.vision_patches(R.picture_pixels(p)) for p in pics))
    ids, tags = R.presentation(tok, "two of them", [R.vision_tokens(g) for g in grids])
    want_pos, _ = model.model.get_rope_index(torch.tensor([ids]), torch.tensor(StubProcessor().create_mm_token_type_ids(
        [ids])), image_grid_thw=torch.cat(grids))
    assert torch.equal(R.mrope_positions(ids, 2, grids), want_pos[:, 0])
    want = get_qwen3vl_prompt_embeds(model, StubProcessor(), ids,
                                     {"pixel_values": torch.cat(patches), "image_grid_thw": torch.cat(grids)},
                                     text_encoder_layer=layers, device=torch.device("cpu"), dtype=torch.float32)[0]
    got, got_tags = R.encode_reference_prompt(text, tok, vision, "two of them", pics)
    assert torch.equal(got_tags, torch.tensor(tags))
    exact = _encode_fp32(text, tok, vision, pics)
    assert got.dtype == torch.bfloat16 and torch.equal(got, exact.to(torch.bfloat16))
    assert torch.allclose(exact, want, atol=1e-5, rtol=1e-4)
    # negative controls: plain positions, no DeepStack, or the pictures left out all move the result
    floor = float((exact - want).abs().max())
    for wrong in (_encode_fp32(text, tok, vision, pics, plain_positions=True),
                  _encode_fp32(text, tok, vision, pics, deepstack=False),
                  _encode_fp32(text, tok, vision, pics, splice=False)):
        assert float((wrong - want).abs().max()) > 100 * max(floor, 1e-7)


def _encode_fp32(text, tok, vision, pics, monkeypatch=None, plain_positions=False, deepstack=True, splice=True):
    """encode_reference_prompt in fp32 (and, for the controls, with a part left out)."""
    with pytest.MonkeyPatch.context() as mp:
        if plain_positions:
            mp.setattr(R, "mrope_positions", lambda ids, pad, grids: torch.arange(len(ids)).view(1, -1).expand(3, -1))
        if not deepstack or not splice:
            real_vision = vision.forward

            def patched(*a, **k):
                out = real_vision(*a, **k)
                if not deepstack:
                    out.deepstack_features = [d * 0 for d in out.deepstack_features]
                if not splice:
                    out.pooler_output = out.pooler_output * 0
                return out

            mp.setattr(vision, "forward", patched)
        emb, _ = R.encode_reference_prompt(text, tok, vision, "two of them", pics, out_dtype=torch.float32)
    return emb


def test_vision_tower_loads_from_a_text_encoder_file(tmp_path):
    """The tower takes the file's visual.* tensors (Comfy-Org's layout), keys stripped; a file without them is
    refused, and an HF folder's index names the shard that holds them."""
    from safetensors.torch import save_file

    cfg = dict(R.VISION_CONFIG, depth=2, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=64,
               num_position_embeddings=16, deepstack_visual_indexes=[0, 1])
    torch.manual_seed(0)
    src = R.build_vision_tower(None, cfg)
    state = {f"visual.{k}": v.to(torch.bfloat16).contiguous() for k, v in src.state_dict().items()}
    state["model.layers.0.mlp.down_proj.weight"] = torch.zeros(2, 2)
    f = tmp_path / "te.safetensors"
    save_file(state, str(f))
    assert R.file_has_vision(f)
    tower = R.build_vision_tower(R.read_vision_file(f), cfg)
    assert next(tower.parameters()).dtype == torch.float32
    assert not any(p.device.type == "meta" for p in list(tower.parameters()) + list(tower.buffers()))
    for k, v in src.state_dict().items():
        assert torch.equal(tower.state_dict()[k], v.to(torch.bfloat16).float())
    pix = R.picture_pixels(pictures()[0])
    patches, grid = R.vision_patches(pix)
    with torch.no_grad():
        a = tower(patches, grid_thw=grid).pooler_output
    assert a.shape == (R.vision_tokens(grid), 64) and torch.isfinite(a).all()
    bare = tmp_path / "bare.safetensors"
    save_file({"model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2)}, str(bare))
    assert not R.file_has_vision(bare)
    with pytest.raises(ValueError, match="no vision tower"):
        R.read_vision_file(bare)
    te_dir = tmp_path / "text_encoder"
    te_dir.mkdir()
    (te_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"model.visual.blocks.0.attn.qkv.weight": "model-00014-of-00014.safetensors", '
        '"model.language_model.layers.0.mlp.up_proj.weight": "model-00001-of-00014.safetensors"}}')
    assert R.vision_shards(te_dir) == ["model-00014-of-00014.safetensors"]


def test_ensure_vision_weights_checks_before_training(tmp_path):
    from safetensors.torch import save_file

    from rulztrainer.config import TrainConfig

    bare = tmp_path / "bare.safetensors"
    save_file({"model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2)}, str(bare))
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", model_source="files", text_encoder_file=str(bare))
    with pytest.raises(ValueError, match="holds no vision tower"):
        R.ensure_vision_weights(cfg, None)
    # a folder of the person's own (not the trainer's download) that lacks the shard: named, not fetched
    te_dir = tmp_path / "mine" / "text_encoder"
    te_dir.mkdir(parents=True)
    (te_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"model.visual.blocks.0.attn.qkv.weight": "model-00014-of-00014.safetensors"}}')
    own = TrainConfig(model_path=str(tmp_path / "mine"))
    with pytest.raises(FileNotFoundError, match="model-00014-of-00014"):
        R.ensure_vision_weights(own, tmp_path / "mine")
    (te_dir / "model-00014-of-00014.safetensors").write_bytes(b"x")
    R.ensure_vision_weights(own, tmp_path / "mine")  # (present: nothing to do)


def test_reference_pictures_are_sized_and_encoded_like_comfyui(tmp_path):
    from PIL import Image

    path = tmp_path / "p.png"
    Image.new("RGB", (900, 600), (200, 10, 10)).save(path)
    img = R.load_reference(path, 500, 400)  # the clip renders at 480 x 384 (whole 32 px)
    assert img.size == R.reference_size(900, 600, 480, 384) == (512, 352)
    seen = {}

    class Arch:
        def encode_images(self, vae, images):
            seen["images"] = images
            return torch.zeros(1, 24, images.shape[2] // 16, images.shape[3] // 16)

    z = R.encode_reference_latent(Arch(), None, path, 500, 400)
    assert z.shape == (1, 24, 22, 32) and seen["images"].shape == (1, 3, 352, 512)
    assert torch.allclose(seen["images"][0, :, 5, 5], torch.tensor([200, 10, 10]) / 127.5 - 1.0, atol=1e-6)


# ---------------------------------------------------------------- settings
def test_settings_are_off_by_default_and_checked(caplog):
    from rulztrainer.config import TrainConfig

    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va")
    assert cfg.sample_reference_images == [] and not cfg.h3_references_on()
    cfg.validate_h3_references()
    ok = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39,
                     sample_reference_images=["a.png; b.png", "", "c.png"])
    ok.validate_h3_references()
    assert ok.h3_reference_lists() == [["a.png", "b.png"], [], ["c.png"]] and ok.h3_references_on()
    assert TrainConfig.from_dict(ok.to_dict()).sample_reference_images == ok.sample_reference_images
    with pytest.raises(ValueError, match="at most 2"):
        TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39,
                    sample_reference_images=["a.png;b.png;c.png"]).validate_h3_references()
    with pytest.raises(ValueError, match="list of strings"):
        TrainConfig(sample_reference_images="a.png").validate_h3_references()
    # left-overs: warned and ignored, never refused
    for kw, why in ((dict(model_path="MiniMaxAI/MiniMax-H3#ref2va"), "sample_frames is 1"),
                    (dict(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39), "FL2VA base"),
                    (dict(model_arch="wan22_14b_i2v", sample_frames=33), "wan22_14b_i2v")):
        left = TrainConfig(sample_reference_images=["a.png"], **kw)
        caplog.clear()
        with caplog.at_level("WARNING", logger="rulztrainer"):
            left.validate_h3_references()
        assert any("ignored" in r.message and why in r.message for r in caplog.records)
        assert not left.h3_references_on()
    # the base is the model the samples render: a Ref2VA file, or a sampling model
    assert TrainConfig(model_source="files", transformer_file="/m/minimax_h3_ref2va_bf16.safetensors",
                       model_path="MiniMaxAI/MiniMax-H3", sample_frames=39,
                       sample_reference_images=["a.png"]).h3_references_on()
    assert not TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_model_path="MiniMaxAI/MiniMax-H3",
                           sample_frames=39, sample_reference_images=["a.png"]).h3_references_on()


def test_arch_sends_references_to_the_reference_sampler(monkeypatch):
    from rulztrainer import archs
    from rulztrainer.config import TrainConfig
    from rulztrainer.h3 import sampler

    seen = {}
    monkeypatch.setattr(sampler, "sample", lambda *a, **kw: seen.setdefault("plain", kw))
    monkeypatch.setattr(K, "sample_keyframes", lambda *a, **kw: seen.setdefault("refs", kw))
    arch = archs.get_arch(TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va"))
    assert arch.reference_samples is True
    arch.sample(None, None, None, None, None, width=64, height=64, refs=None, pos_tags=None)
    assert "refs" not in seen and "refs" not in seen["plain"] and "pos_tags" not in seen["plain"]
    arch.sample(None, None, None, None, None, width=64, height=64, refs=["z"], pos_tags="t")
    assert seen["refs"]["refs"] == ["z"] and seen["refs"]["pos_tags"] == "t" and seen["refs"]["keyframes"] == []
    for name in ("p_h3_image", "minimax_h3_image"):
        assert archs.get_arch(TrainConfig(model_arch=name)).reference_samples is False


# ---------------------------------------------------------------- the trainer
def _shell_trainer(cfg, tmp_path):
    from rulztrainer import archs
    from rulztrainer.trainer import Trainer

    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.arch, tr.job_dir, tr.race, tr.edit_pairs = cfg, archs.get_arch(cfg), tmp_path, None, []
    tr.start_images = []
    return tr


def test_trainer_puts_the_pictures_on_their_sample_clips_only(tmp_path):
    from rulztrainer.config import TrainConfig

    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for p in (a, b):
        p.write_bytes(b"x")
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39, sample_prompts=["one", "two", "3"],
                      sample_reference_images=[f"{a};{b}", ""], cache_dir=str(tmp_path / "cache"))
    tr = _shell_trainer(cfg, tmp_path)
    jobs = tr._setup_reference_images(cfg)
    assert tr.reference_jobs == {0: [str(a), str(b)], 2: [str(a), str(b)]}  # (by index, repeated)
    assert [refs for _, refs in jobs] == [[str(a), str(b)]] * 2 and jobs[0][0] == "one"
    sj = tr._sample_jobs(10)
    assert [j.ref_images for j in sj] == [(str(a), str(b)), (), (str(a), str(b))]
    assert sj[0].text_path == R.reference_cache_path(cfg, "one", [str(a), str(b)], cfg.sample_width,
                                                     cfg.sample_height)
    assert sj[1].text_path is None
    assert sj[0].shape_key != sj[1].shape_key
    # the cache key follows the pictures, the prompt and the clip size
    p0 = sj[0].text_path
    assert R.reference_cache_path(cfg, "two", [str(a), str(b)], cfg.sample_width, cfg.sample_height) != p0
    assert R.reference_cache_path(cfg, "one", [str(a)], cfg.sample_width, cfg.sample_height) != p0
    assert R.reference_cache_path(cfg, "one", [str(a), str(b)], 512, cfg.sample_height) != p0
    import os

    os.utime(a, ns=(1, 1))
    assert R.reference_cache_path(cfg, "one", [str(a), str(b)], cfg.sample_width, cfg.sample_height) != p0
    # off: nothing set, the jobs as before
    off = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39, sample_prompts=["one"])
    tr = _shell_trainer(off, tmp_path)
    assert tr._setup_reference_images(off) == [] and tr.reference_jobs == {}
    job = tr._sample_jobs(10)[0]
    assert job.ref_images == () and job.text_path is None and tr._reference_render_kwargs(None, job) == {}
    # the FL2VA base: left out (config warned), the run as before
    fl = TrainConfig(model_path="MiniMaxAI/MiniMax-H3", sample_frames=39, sample_prompts=["one"],
                     sample_reference_images=[str(a)])
    tr = _shell_trainer(fl, tmp_path)
    assert tr._setup_reference_images(fl) == [] and tr._sample_jobs(10)[0].ref_images == ()
    # a missing picture stops the run at setup
    cfg.sample_reference_images = [str(tmp_path / "gone.png")]
    with pytest.raises(ValueError, match="not found"):
        _shell_trainer(cfg, tmp_path)._setup_reference_images(cfg)


def test_trainer_renders_with_the_cached_tags_and_each_picture_once(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from rulztrainer.config import TrainConfig
    from rulztrainer.trainer import RenderJob

    a = tmp_path / "a.png"
    a.write_bytes(b"x")
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39, sample_reference_images=[str(a)])
    tr = _shell_trainer(cfg, tmp_path)
    cache = tmp_path / "c.safetensors"
    save_file({"embeds": torch.zeros(4, 8), "tags": torch.tensor([1, 0, 0, 1])}, str(cache))
    calls = []
    monkeypatch.setattr(tr.arch, "encode_reference", lambda vae, path, w, h: calls.append((path, w, h)) or path)
    job = RenderJob("p", 768, 512, 8, 1.0, 1, tmp_path / "o.png", "s", frames=39, text_path=cache,
                    ref_images=(str(a),))
    slot = type("Slot", (), {"vae": "vae"})()
    got = tr._reference_render_kwargs(slot, job)
    assert got["refs"] == [str(a)] and torch.equal(got["pos_tags"], torch.tensor([1, 0, 0, 1]))
    tr._reference_render_kwargs(slot, job)
    assert calls == [(str(a), 768, 512)]


def test_trainer_caches_the_prompts_while_the_text_encoder_is_loaded(tmp_path, monkeypatch):
    """cache_reference_prompts: the vision tower is loaded only for what is missing, each prompt saved with its
    tags, the tower let go after."""
    from PIL import Image
    from safetensors.torch import load_file

    from rulztrainer.config import TrainConfig

    a = tmp_path / "a.png"
    Image.new("RGB", (96, 64), (1, 2, 3)).save(a)
    cfg = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39, cache_dir=str(tmp_path / "c"),
                      sample_width=128, sample_height=128)
    loads, seen = [], []
    monkeypatch.setattr(R, "load_vision_tower", lambda c, d, dev: loads.append(dev) or "tower")

    def fake_encode(te, tok, tower, prompt, pics, max_length, out_dtype=torch.bfloat16):
        seen.append((tower, prompt, [p.size for p in pics]))
        return torch.ones(3, 8, dtype=torch.bfloat16), torch.tensor([1, 0, 1])

    monkeypatch.setattr(R, "encode_reference_prompt", fake_encode)
    te = torch.nn.Embedding(4, 8)
    te.get_input_embeddings = lambda: te
    jobs = [("one", [str(a)])]
    assert R.cache_reference_prompts(cfg, None, te, None, jobs) == 1
    assert loads == ["cpu"] and seen == [("tower", "one", [(96, 64)])]
    saved = load_file(str(R.reference_cache_path(cfg, "one", [str(a)], 128, 128)))
    assert torch.equal(saved["tags"], torch.tensor([1, 0, 1])) and saved["embeds"].shape == (3, 8)
    assert R.cache_reference_prompts(cfg, None, te, None, jobs) == 0 and loads == ["cpu"]  # (cached: no tower)


# ---------------------------------------------------------------- the WebUI
def test_webui_shows_the_field_for_the_ref2va_base_only():
    import webui

    assert webui.h3_references_visible("MiniMax-H3-Ref2VA") is True
    assert webui.h3_references_visible("MiniMax-H3-FL2VA") is False
    assert webui.h3_references_visible("MiniMax-H3-FL2VA", sample_model_path="MiniMaxAI/MiniMax-H3#ref2va") is True
    # a fine-tune renders its own model: the sampling model does not decide the base
    assert webui.h3_references_visible("MiniMax-H3-FL2VA", sample_model_path="MiniMaxAI/MiniMax-H3#ref2va",
                                       finetune=True) is False
    assert webui.h3_references_visible("MiniMax-H3-Ref2VA", sample_model_path="MiniMaxAI/MiniMax-H3",
                                       finetune=True) is True
    # exactly one of the two picture fields shows for an H3 run
    for preset in ("MiniMax-H3-FL2VA", "MiniMax-H3-Ref2VA"):
        assert webui.h3_references_visible(preset) != webui.h3_keyframes_visible(preset)
    assert webui.h3_references_visible("Wan 2.2 I2V-A14B") is False
    assert webui.reference_lines("a.png;b.png\n\nc.png\n\n") == ["a.png;b.png", "", "c.png"]


def test_webui_form_round_trip_keeps_the_pictures_where_they_act():
    from rulztrainer.config import TrainConfig

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_h3_keyframes import _form

    loaded = TrainConfig(model_path="MiniMaxAI/MiniMax-H3#ref2va", sample_frames=39,
                         sample_reference_images=["/d/a.png;/d/b.png", "", "/d/c.png"], datasets=[{"path": "a"}])
    f = _form(loaded)
    assert f.w["sample_reference_images"].value == "/d/a.png;/d/b.png\n\n/d/c.png"
    out = f.to_config()
    assert out.sample_reference_images == ["/d/a.png;/d/b.png", "", "/d/c.png"] and out.h3_references_on()
    f.w["model_preset"].value = "MiniMax-H3-FL2VA"  # the other base: the hidden pictures are dropped
    out = f.to_config()
    assert out.sample_reference_images == []
    out.validate_h3_references()


def test_check_script_imports_quietly(capsys):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_h3_reference.py"
    spec = importlib.util.spec_from_file_location("check_h3_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # nothing may run at import: no model, no GPU, no argument parsing
    assert capsys.readouterr().out == ""
    args = mod.parse_args(["m_ref2va.safetensors", "--ref", "a.png", "--ref", "b.png", "--prompt", "x"])
    cfg = mod.build_config(args)
    assert cfg.arch_name() == "minimax_h3" and cfg.sample_reference_images == ["a.png;b.png"]
    assert cfg.h3_references_on() and cfg.transformer_file == "m_ref2va.safetensors"
    with pytest.raises(SystemExit, match="FL2VA base"):
        mod.build_config(mod.parse_args(["m_fl2va.safetensors", "--ref", "a.png", "--prompt", "x"]))
    assert mod.psnr(torch.zeros(4, 4, 3).numpy(), torch.zeros(4, 4, 3).numpy()) == float("inf")
