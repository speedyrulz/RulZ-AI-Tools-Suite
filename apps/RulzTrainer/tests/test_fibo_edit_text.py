"""FIBO 2.0 edit-prompt text, without model weights: the ComfyUI edit JSON, the VLM resize, and a fake encoder.

No network and no checkpoint. A Qwen3-VL processor snapshot in the local HF cache is used read-only for the
<|image_pad|> expansion test; otherwise that test is skipped.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.fibo import loading as L  # noqa: E402
from rulztrainer.fibo import prompts as P  # noqa: E402
from rulztrainer.fibo import single_file as SF  # noqa: E402
from rulztrainer.moss import single_file as moss_sf  # noqa: E402

# Full chat strings, written out (ComfyUI's template around the compact edit JSON). Key order is image,
# structured_caption, edit_instruction. ensure_ascii is off, so the quotes and the Chinese stay as they are.
_PLAIN = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","edit_instruction":"make the sky \\"red\\""}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_CAPTION = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","structured_caption":{"short_description":"a cat",'
    '"objects":[{"name":"cat"}],"style_medium":"photo"},"edit_instruction":"add a hat"}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_STRUCTURED = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","structured_caption":{"short_description":"red barn",'
    '"style_medium":"oil"},"edit_instruction":"make it night"}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_NO_INSTRUCTION = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","edit_instruction":"{\\"short_description\\":\\"一只猫\\",'
    '\\"objects\\":[]}"}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_NON_ASCII = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","edit_instruction":"把天空变成红色"}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_NULL = (
    '<|im_start|>user\n'
    '{"short_description":"","objects":[],"background_setting":"","lighting":{},"aesthetics":{},'
    '"photographic_characteristics":{},"style_medium":"","context":"","artistic_style":""}<|im_end|>\n'
    '<|im_start|>assistant\n'
)
_RENDER = (
    '<|im_start|>user\n'
    '{"image":"<|vision_start|><|image_pad|><|vision_end|>","structured_caption":{"short_description":"sign",'
    '"text_render":[]},"edit_instruction":"translate it"}<|im_end|>\n'
    '<|im_start|>assistant\n'
)

_CAPTION_IN = (
    '{"short_description":"a cat","objects":[{"name":"cat","location":"","texture":null}],"background_setting":"",'
    '"aesthetic_score":4,"preference_score":2,"style_medium":"photo","edit_instruction":"add a hat"}'
)
_STRUCTURED_IN = (
    '{"note":"drop me","structured_caption":{"short_description":"red barn","lighting":{},"aesthetic_score":7,'
    '"style_medium":"oil"},"edit_instruction":"make it night"}'
)
_NO_INSTRUCTION_IN = '{"short_description":"一只猫","objects":[]}'
_RENDER_IN = '{"short_description":"sign","text_render":[],"edit_instruction":"translate it"}'


def test_edit_prompt_strings_match_comfy():
    assert P.edit_prompt('make the sky "red"') == (_PLAIN, True)
    assert P.edit_prompt(_CAPTION_IN) == (_CAPTION, True)
    assert P.edit_prompt(_STRUCTURED_IN) == (_STRUCTURED, True)
    assert P.edit_prompt(_NO_INSTRUCTION_IN) == (_NO_INSTRUCTION, True)
    assert P.edit_prompt("把天空变成红色") == (_NON_ASCII, True)
    assert P.edit_prompt("") == (_NULL, False)
    assert P.edit_prompt("  \n") == (_NULL, False)
    assert P.edit_prompt(_RENDER_IN) == (_RENDER, True)
    # a JSON array is not an object: the whole text is the instruction, and the picture is encoded
    text, use = P.edit_prompt("[1, 2]")
    assert use and '"edit_instruction":"[1, 2]"' in text and "structured_caption" not in text


def test_smart_resize_thumbnail_and_grid_sizes():
    # Qwen2-VL's rule, including Python's banker's round (round(62.5) == 62): 2000 snaps to 1984, then the max-pixel
    # shrink lands on 1248. 20x30 is under the minimum and grows.
    assert L.smart_resize(2000, 2000) == (1248, 1248)
    assert L.smart_resize(20, 30) == (64, 96)
    assert L.smart_resize(768, 768) == (768, 768)
    assert L.smart_resize(512, 512) == (512, 512)
    assert L.smart_resize(439, 768) == (448, 768)
    assert L.smart_resize(768, 115) == (768, 128)

    # PIL size is (width, height). 300x2000 is width 300, height 2000.
    expect = {(1024, 1024): (768, 768), (1344, 768): (768, 448), (512, 512): (512, 512), (300, 2000): (128, 768),
              (2000, 300): (768, 128)}
    for (width, height), size in expect.items():
        image = Image.new("RGB", (width, height), (10, 20, 30))
        out = L.prepare_vlm_image(image)
        assert out.size == size and out.mode == "RGB"
        assert out.getpixel((0, 0)) == (10, 20, 30)
        assert out.getpixel((size[0] // 2, size[1] // 2)) == (10, 20, 30)


def test_resize_8bit_is_antialiased_bicubic_then_round():
    torch.manual_seed(0)
    image = torch.rand(1, 40, 70, 3)
    got = L._resize_8bit(image, 32, 64)
    ref = torch.nn.functional.interpolate(image.movedim(-1, 1), size=(32, 64), mode="bicubic", antialias=True)
    ref = ref.mul(255.0).round().clamp(0, 255).div(255.0).movedim(1, -1)
    assert torch.equal(got, ref)
    raw = torch.nn.functional.interpolate(image.movedim(-1, 1), size=(32, 64), mode="bicubic", antialias=True)
    raw = raw.movedim(1, -1)
    assert not torch.equal(got, raw)
    # a flat picture survives the 8-bit round on the way through the grid (512 is already on it)
    flat = Image.new("RGB", (512, 512), (7, 8, 9))
    out = L.prepare_vlm_image(flat)
    assert out.size == (512, 512)
    pix = torch.tensor(np.asarray(out))
    assert torch.equal(pix, torch.tensor([7, 8, 9], dtype=torch.uint8).expand_as(pix))


class _FakeTE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(64, 8)
        with torch.no_grad():  # the same table in every fake, so two encoders of one prompt match
            self.embed.weight.copy_(torch.linspace(-1, 1, self.embed.weight.numel()).reshape_as(self.embed.weight))
        self.calls = []

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, pixel_values=None,
                image_grid_thw=None, mm_token_type_ids=None, use_cache=None, **kwargs):
        self.calls.append(dict(
            ids=input_ids.detach().cpu().clone(),
            mask=None if attention_mask is None else attention_mask.detach().cpu().clone(),
            pixels=None if pixel_values is None else tuple(pixel_values.shape),
            mm=None if mm_token_type_ids is None else int(mm_token_type_ids.sum()),
            use_cache=use_cache,
        ))
        hidden = self.embed(input_ids.remainder(self.embed.num_embeddings))
        return SimpleNamespace(hidden_states=tuple(hidden + i for i in range(36)))


class _FakeTok:
    def __init__(self):
        self.seen = []

    def __call__(self, text, return_tensors=None, truncation=None, **kwargs):
        if isinstance(text, list):
            text = text[0]
        self.seen.append(text)
        n = text.count("<|image_pad|>")
        if n:
            ids = [1, 2] + [151655] * n + [3]
        else:
            ids = [10, 11, 20 + (sum(map(ord, text)) % 30)]
        row = torch.tensor(ids)
        if return_tensors == "pt":
            return {"input_ids": row.unsqueeze(0)}
        return {"input_ids": row}


class _FakeImages:
    merge_size = 2

    def __init__(self):
        self.calls = []

    def __call__(self, images=None, do_resize=True, return_tensors=None, **kwargs):
        self.calls.append({"do_resize": do_resize, "sizes": [im.size for im in images],
                           "return_tensors": return_tensors})
        # 1*4*4 patches, merge 2 -> 4 placeholder tokens
        return {"pixel_values": torch.zeros(4, 8), "image_grid_thw": torch.tensor([[1, 4, 4]])}


class _FakeProcessor:
    def __init__(self):
        self.image_processor = _FakeImages()
        self.tokenizer = _FakeTok()
        self.calls = []

    def __call__(self, text=None, **kwargs):
        self.calls.append({"text": list(text), "kwargs": kwargs})
        return self.tokenizer(text[0], return_tensors="pt")


def _pair():
    return _FakeTE(), _FakeProcessor()


def test_none_image_matches_text_only_call_and_output():
    prompts = ["keep the hat", "a second sentence"]
    te_a, proc_a = _pair()
    te_b, proc_b = _pair()
    plain = L.encode_prompts(te_a, proc_a, prompts)
    none_images = L.encode_prompts(te_b, proc_b, prompts, images=[None, None])
    assert len(plain) == 2 and all(torch.equal(a, b) for a, b in zip(plain, none_images))
    assert len(te_a.calls) == len(te_b.calls)
    for left, right in zip(te_a.calls, te_b.calls):
        assert torch.equal(left["ids"], right["ids"]) and torch.equal(left["mask"], right["mask"])
        assert left["pixels"] is None and right["pixels"] is None and left["use_cache"] == right["use_cache"]
    assert proc_a.calls == proc_b.calls
    assert proc_a.image_processor.calls == [] and proc_b.image_processor.calls == []
    assert te_a.calls[0]["pixels"] is None and te_a.calls[0]["mask"] is not None
    assert "images" in proc_a.calls[0]["kwargs"] and proc_a.calls[0]["kwargs"]["images"] is None
    assert "<|image_pad|>" not in proc_a.calls[0]["text"][0] and "keep the hat" in proc_a.calls[0]["text"][0]
    one = L.encode_prompt(te_a, proc_a, prompts[0])
    # encode_prompt(image=None) is the same text-only row (a second forward of the same ids)
    assert torch.equal(one, plain[0])


def test_images_go_to_the_processor_without_resize_and_stay_aligned():
    picture = Image.new("RGB", (1024, 1024), (1, 2, 3))
    prompts = ["keep the hat", "   ", "make it blue", "bbbb"]
    images = [None, picture, picture, None]
    te, proc = _pair()
    rows = L.encode_prompts(te, proc, prompts, images=images)
    assert len(rows) == 4
    solo_keep = L.encode_prompts(_FakeTE(), _FakeProcessor(), ["keep the hat"])[0]
    solo_null = L.encode_prompts(_FakeTE(), _FakeProcessor(), [P.NULL_CAPTION])[0]
    solo_bbbb = L.encode_prompts(_FakeTE(), _FakeProcessor(), ["bbbb"])[0]
    assert torch.equal(rows[0], solo_keep)
    assert torch.equal(rows[1], solo_null)  # empty prompt: null caption, picture dropped
    assert torch.equal(rows[3], solo_bbbb)
    assert not torch.equal(rows[2], solo_keep)
    assert rows[2].shape[0] == 6 and rows[2].dtype == torch.bfloat16 and rows[2].device.type == "cpu"
    assert len(proc.image_processor.calls) == 1
    assert proc.image_processor.calls[0]["do_resize"] is False
    assert proc.image_processor.calls[0]["sizes"] == [(768, 768)]
    assert proc.image_processor.calls[0]["return_tensors"] == "pt"
    assert proc.tokenizer.seen[-1].count("<|image_pad|>") == 4
    image_calls = [c for c in te.calls if c["pixels"] is not None]
    text_calls = [c for c in te.calls if c["pixels"] is None]
    assert len(image_calls) == 1 and image_calls[0]["mm"] == 4 and image_calls[0]["use_cache"] is False
    assert image_calls[0]["mask"] is None
    assert text_calls and all(c["mask"] is not None for c in text_calls)
    with pytest.raises(ValueError, match="same length"):
        L.encode_prompts(te, proc, prompts, images=[picture])


def test_image_without_an_image_processor_raises():
    class _Bare:
        def __call__(self, text=None, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    te = _FakeTE()
    with pytest.raises(ValueError, match="no image processor"):
        L.encode_prompts(te, _Bare(), ["paint it"], images=[Image.new("RGB", (32, 32))])


def test_single_file_without_vision_raises(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "qwen3vl_text_only.safetensors"
    save_file({"model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2)}, str(path))
    with pytest.raises(ValueError, match="this text encoder file has no vision tower; edit training needs the full Qwen3-VL-4B"):
        SF.load_vision_text_encoder_file(path, device="cpu", quant="none")


def test_vision_quantweights_become_bf16_and_language_stays_quantized():
    visual_q = Q.quantize_weight(torch.randn(8, 8), "int8")
    language_q = Q.quantize_weight(torch.randn(8, 8), "int8")
    state = {
        "model.visual.patch_embed.proj.weight": torch.zeros(4, 3, 2, 2, 2),
        "model.visual.blocks.0.attn.proj.weight": visual_q,
        "model.language_model.layers.0.self_attn.q_proj.weight": language_q,
        "lm_head.weight": torch.zeros(4, 4),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2),  # a text-only key beside the tower
    }
    assert SF.has_vision_tower(state)
    out = SF.to_qwen3vl_state(state)
    assert "lm_head.weight" not in out
    assert isinstance(out["visual.blocks.0.attn.proj.weight"], torch.Tensor)
    assert out["visual.blocks.0.attn.proj.weight"].dtype == torch.bfloat16
    assert torch.equal(out["visual.blocks.0.attn.proj.weight"], visual_q.dequantize(torch.bfloat16))
    assert isinstance(out["language_model.layers.0.self_attn.q_proj.weight"], Q.QuantWeight)
    assert out["language_model.layers.0.mlp.down_proj.weight"].shape == (2, 2)
    assert out["visual.patch_embed.proj.weight"].dtype == torch.bfloat16


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(1024, 1024, bias=False)


class _TwoTowers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = _Tower()
        self.language_model = _Tower()


def test_int8_quantizes_language_linears_and_not_the_vision_tower():
    with torch.device("meta"):
        model = _TwoTowers()
    state = {"visual.proj.weight": torch.randn(1024, 1024), "language_model.proj.weight": torch.randn(1024, 1024)}
    moss_sf.install_state(model, state, "int8", torch.bfloat16, quant_filter=SF.LANGUAGE_QUANT_FILTER)
    assert isinstance(model.visual.proj, torch.nn.Linear)
    assert model.visual.proj.weight.dtype == torch.bfloat16
    assert isinstance(model.language_model.proj, Q.QuantLinear)


def _shape(shape):
    return SimpleNamespace(shape=shape)


def test_vision_config_from_4b_shapes():
    state = {
        "visual.patch_embed.proj.weight": _shape((1024, 3, 2, 16, 16)),
        "visual.pos_embed.weight": _shape((2304, 1024)),
        "visual.blocks.0.mlp.linear_fc1.weight": _shape((4096, 1024)),
        "visual.merger.linear_fc2.weight": _shape((2560, 4096)),
    }
    for i in range(24):
        state[f"visual.blocks.{i}.norm1.weight"] = _shape((1024,))
    for i in range(3):
        state[f"visual.deepstack_merger_list.{i}.norm.weight"] = _shape((4096,))
    cfg = SF.vision_config_from_state(state)
    assert cfg["depth"] == 24 and cfg["hidden_size"] == 1024 and cfg["intermediate_size"] == 4096
    assert cfg["out_hidden_size"] == 2560 and cfg["deepstack_visual_indexes"] == [5, 11, 17]
    assert cfg["patch_size"] == 16 and cfg["temporal_patch_size"] == 2 and cfg["num_heads"] == 16
    assert cfg["num_position_embeddings"] == 2304 and cfg["in_channels"] == 3
    assert cfg["rope_parameters"] == {"rope_type": "axial", "rope_theta": 10000.0}
    from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

    text = json.loads(SF._TEXT_JSON.read_text(encoding="utf-8"))
    Qwen3VLTextConfig(**text)
    Qwen3VLVisionConfig(**cfg)
    Qwen3VLConfig(text_config=text, vision_config=cfg, image_token_id=151655, video_token_id=151656,
                  vision_start_token_id=151652, vision_end_token_id=151653)


def test_edit_image_processor_is_qwen3vl_normalization():
    proc = L._edit_image_processor()
    assert list(proc.image_mean) == [0.5, 0.5, 0.5] and list(proc.image_std) == [0.5, 0.5, 0.5]
    assert proc.patch_size == 16 and proc.merge_size == 2 and proc.temporal_patch_size == 2
    assert proc.do_rescale and proc.do_normalize


def _qwen_processor_snapshot():
    roots = []
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]))
    roots.append(Path(r"C:\ai\ComfyUI\models\diffusion_models"))
    roots.append(Path.home() / ".cache" / "huggingface")
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    seen = set()
    for root in roots:
        hub = root / "hub" if (root / "hub").is_dir() else root
        repo = hub / "models--Qwen--Qwen3-VL-4B-Instruct" / "snapshots"
        if not repo.is_dir() or repo in seen:
            continue
        seen.add(repo)
        for snap in repo.iterdir():
            if (snap / "preprocessor_config.json").is_file() and (snap / "tokenizer_config.json").is_file():
                return snap
    return None


def test_image_pad_expansion_from_hf_cache():
    folder = _qwen_processor_snapshot()
    if folder is None:
        pytest.skip("no Qwen3-VL-4B processor snapshot in the local HF cache "
                    "(HF_HOME / C:\\ai\\ComfyUI\\models\\diffusion_models / ~/.cache/huggingface have no snapshots "
                    "directory with preprocessor_config.json); not downloading")
    from transformers import Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(str(folder), local_files_only=True)
    image = L.prepare_vlm_image(Image.new("RGB", (64, 64), (4, 5, 6)))
    pixels = processor.image_processor(images=[image], do_resize=False, return_tensors="pt")
    grid = pixels["image_grid_thw"].reshape(-1, 3)
    n = int(grid.prod(-1)[0].item()) // int(processor.image_processor.merge_size) ** 2
    text = P.PROMPT_TEMPLATE.format('{"image":"<|vision_start|><|image_pad|><|vision_end|>","edit_instruction":"x"}')
    parts = text.split("<|image_pad|>")
    expanded = parts[0] + "<|image_pad|>" * n + parts[1]
    ids = processor.tokenizer(expanded, return_tensors="pt", truncation=False)["input_ids"]
    assert int((ids == processor.image_token_id).sum()) == n and n > 1


def _local_qwen_tokenizer():
    cand = Path(r"\\wsl.localhost\Ubuntu-24.04\home\jeff\ComfyUI\comfy\text_encoders\qwen25_tokenizer")
    if (cand / "tokenizer_config.json").is_file():
        return cand
    return None


def test_processor_from_local_tokenizer_expands_image_pad():
    """The single-file path builds the processor around a local tokenizer. Uses the ComfyUI checkout read-only."""
    folder = _local_qwen_tokenizer()
    if folder is None:
        pytest.skip("ComfyUI qwen25_tokenizer is not on this machine; not downloading a tokenizer")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    processor = L.processor_from_tokenizer(tok)
    assert processor.image_processor.merge_size == 2 and list(processor.image_processor.image_mean) == [0.5, 0.5, 0.5]
    image = L.prepare_vlm_image(Image.new("RGB", (64, 96), (3, 3, 3)))
    pixels = processor.image_processor(images=[image], do_resize=False, return_tensors="pt")
    grid = pixels["image_grid_thw"].reshape(-1, 3)
    n = int(grid.prod(-1)[0].item()) // int(processor.image_processor.merge_size) ** 2
    assert n == (image.size[0] // 16) * (image.size[1] // 16) // 4
    text, use = P.edit_prompt("paint the door")
    assert use
    parts = text.split("<|image_pad|>")
    expanded = parts[0] + "".join("<|image_pad|>" * n + part for part in parts[1:])
    ids = processor.tokenizer(expanded, return_tensors="pt", truncation=False)["input_ids"]
    token_id = processor.image_token_id
    assert int((ids == token_id).sum()) == n


def test_tiny_vision_text_model_keeps_vision_bf16():
    """A tiny Qwen3VLModel, not the 4B checkpoint: ropes rebuild, vision QuantWeight becomes bf16, language stays."""
    text = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, hidden_act="silu", max_position_embeddings=32, rms_norm_eps=1e-6,
        attention_bias=False, tie_word_embeddings=False, use_cache=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3],
                         "mrope_interleaved": True},
    )
    vision = dict(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=4, in_channels=3, patch_size=16,
        spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=4,
        deepstack_visual_indexes=[0], hidden_act="gelu_pytorch_tanh", initializer_range=0.02,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    from transformers import Qwen3VLConfig, Qwen3VLModel

    cfg = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=151655, video_token_id=151656,
                        vision_start_token_id=151652, vision_end_token_id=151653)
    with torch.device("meta"):
        probe = Qwen3VLModel(cfg)
    state = {name: torch.zeros(param.shape, dtype=torch.bfloat16) for name, param in probe.named_parameters()}
    del probe
    proj = state["visual.blocks.0.attn.proj.weight"]
    state["visual.blocks.0.attn.proj.weight"] = Q.quantize_weight(torch.randn(proj.shape), "int8")
    q_proj = state["language_model.layers.0.self_attn.q_proj.weight"]
    state["language_model.layers.0.self_attn.q_proj.weight"] = Q.quantize_weight(torch.randn(q_proj.shape), "int8")
    model = SF.build_vision_text_model(state, "auto", text, vision)
    assert isinstance(model.visual.blocks[0].attn.proj, torch.nn.Linear)
    assert model.visual.blocks[0].attn.proj.weight.dtype == torch.bfloat16
    assert isinstance(model.language_model.layers[0].self_attn.q_proj, Q.QuantLinear)
    vis = model.visual  # (rotary_emb in a newer transformers)
    assert (vis.rotary_emb if hasattr(vis, "rotary_emb") else vis.rotary_pos_emb).inv_freq.device.type == "cpu"
    assert model.language_model.rotary_emb.inv_freq.device.type == "cpu"
    assert model.visual.patch_embed.proj.weight.dtype == torch.bfloat16
    assert not any(t.device.type == "meta" for _, t in (*model.named_parameters(), *model.named_buffers()))
