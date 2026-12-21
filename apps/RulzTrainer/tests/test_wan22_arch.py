import copy
import json

import pytest
import torch
from safetensors.torch import save_file

from rulztrainer import capabilities as caps
from rulztrainer import comfy_files as CF
from rulztrainer import quant as Q
from rulztrainer import remoterender as RR
from rulztrainer.archs import arch_by_name, arch_from_transformer_file, detect_arch, guess_arch_name
from rulztrainer.config import (ARCH_DEFAULT_TARGETS, MODEL_PRESETS, VIDEO_PRESET_FRAMES, WAN22_5B_MEMORY_GB,
                                WAN22_5B_PARAMS, TrainConfig, family_named_in, family_run_defaults,
                                video_data_preset)
from rulztrainer.dataset import text_cache_path
from rulztrainer.lora import export_state_dict, inject_lora
from rulztrainer.wan22 import loading as W
from rulztrainer.wan22.model import Wan22Transformer

torch.set_num_threads(1)

# every Linear of a Wan block: what ai-toolkit adapts (transformer_only over get_transformer_block_names() == ["blocks"],
# diffusers' attn1 / attn2 to_q, to_k, to_v, to_out.0 and ffn.net.0.proj / ffn.net.2, here under ComfyUI's names)
PER_BLOCK = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k",
             "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2")
REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def tiny(seed=0):
    torch.manual_seed(seed)
    return Wan22Transformer(in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=16,
                            num_layers=2, ffn_dim=64, freq_dim=32, text_dim=32)


def test_arch_and_forward():
    arch = arch_by_name("wan22_5b")
    model = tiny()
    names = arch.lora_module_names(model, arch.default_targets, None)
    assert "blocks.0.self_attn.q" in names and "blocks.0.cross_attn.q" in names
    assert "blocks.0.ffn.0" in names
    assert all(name + ".weight" in model.state_dict() for name in names)
    injected = inject_lora(model, 2, 2, arch.default_targets, names=names)
    exported = export_state_dict(injected, fmt=arch.lora_format)
    assert all("diffusion_model." + name + ".lora_down.weight" in exported for name in names)
    assert arch.snap_frames(8) == 5 and arch.latent_frames(8) == 2
    sigmas = arch.reference_sigmas(100, torch.Generator().manual_seed(1), 0)
    assert sigmas.shape == (100,) and torch.all((sigmas > 0) & (sigmas < 1))
    # ai-toolkit's unshifted sigmoid(N(0, 1)): centred on 0.5, not pushed to the noisy end by a shift of 5
    many = arch.reference_sigmas(100000, torch.Generator().manual_seed(2), 0)
    assert abs(float(many.mean()) - 0.5) < 0.01
    result = model(torch.randn(1, 4, 4, 4), torch.tensor([500.]), torch.randn(1, 8, 32))
    result.sum().backward()
    assert injected["blocks.0.self_attn.q"].lora_up.weight.grad is not None


def test_folder_detection(tmp_path):
    folder = tmp_path / "transformer"
    folder.mkdir()
    config = {"_class_name": "WanTransformer3DModel", "in_channels": 48, "num_layers": 30}
    path = folder / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert detect_arch(TrainConfig(), tmp_path).name == "wan22_5b"
    config["in_channels"] = 16
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Wan 2.1"):
        detect_arch(TrainConfig(), tmp_path)
    # the refusals: Wan 2.1 14B / Wan 2.2 A14B (16 channels, 40 blocks), an image-to-video folder, a 48-channel
    # model of another depth; each with wan_family_problem's text
    for change, words in (({"in_channels": 16, "num_layers": 40}, "Wan 2.2 A14B"),
                          ({"in_channels": 36, "num_layers": 40, "image_dim": 1280}, "an image variant"),
                          ({"added_kv_proj_dim": 5120}, "an image variant"),
                          ({"num_layers": 40}, "Wan 2.2 A14B"),
                          ({"num_layers": 24}, "unsupported Wan variant")):
        path.write_text(json.dumps({**config, "in_channels": 48, "num_layers": 30, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=words) as err:
            detect_arch(TrainConfig(), tmp_path)
        assert "trains Wan 2.2 TI2V-5B only" in str(err.value)


def test_text_cache_length(tmp_path):
    a = TrainConfig(model_arch="wan22_5b", cache_dir=str(tmp_path), max_token_length=128)
    b = TrainConfig(model_arch="wan22_5b", cache_dir=str(tmp_path), max_token_length=1024)
    assert text_cache_path(a, "hello") == text_cache_path(b, "hello")
    assert "_512_" in text_cache_path(a, "hello").name
    # the name carries the family: another model's features at 512 tokens in the same cache never meet Wan's
    for other in ("pan2", "zimage", "moss_image", "krea2"):
        c = TrainConfig(model_arch=other, cache_dir=str(tmp_path), max_token_length=512)
        assert text_cache_path(c, "hello") != text_cache_path(a, "hello")
    assert text_cache_path(a, "hello").name.endswith("_512_wan22_5b_wo.safetensors")


class _WordTok:
    """A T5-like tokenizer: a token per word, </s> after the text, cut to max_length with the </s> kept."""

    def _ids(self, text, max_length):
        words = [(m.start(), m.end()) for m in __import__("re").finditer(r"\S+", text)][:max_length - 1]
        return [2 + i % 50 for i in range(len(words))] + [1], list(words) + [(0, 0)]

    def __call__(self, text, max_length=512, padding=None, return_tensors=None, return_offsets_mapping=False,
                 **_):
        if isinstance(text, str):
            ids, offsets = self._ids(text, max_length)
            return {"input_ids": ids, "offset_mapping": offsets}
        rows = [self._ids(t, max_length)[0] for t in text]
        ids = torch.zeros(len(rows), max_length, dtype=torch.long)
        mask = torch.zeros(len(rows), max_length, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)], mask[i, :len(r)] = torch.tensor(r), 1
        return type("Out", (), {"input_ids": ids, "attention_mask": mask})()


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        return type("Out", (), {"last_hidden_state": torch.zeros(*input_ids.shape, 4)})()


def test_prompt_tokens_cut_where_the_cache_cuts():
    """The trigger positions (prompt_tokens) and the cached features (encode_prompts) end at the same token, whatever
    max_token_length says: Wan always reads 512."""
    arch, tok, enc = arch_by_name("wan22_5b"), _WordTok(), _Encoder()
    long = " ".join(f"w{i}" for i in range(700))
    for max_length in (64, 300, 1024):
        rows = arch.encode_prompts(enc, tok, [long, "zxc woman"], max_length)
        for prompt, row in zip([long, "zxc woman"], rows):
            text, offsets, drop, length = arch.prompt_tokens(tok, prompt, max_length)
            assert length == row.shape[0] and drop == 0
        assert rows[0].shape[0] == 512 and rows[1].shape[0] == 3
    embeds, mask = arch.pad_embeds([torch.zeros(3, 4), torch.zeros(5, 4)])
    assert embeds.shape == (2, 512, 4) and mask.sum(1).tolist() == [3, 5]  # WanPipeline's zero padding to 512


# ---------------------------------------------------------------- LoRA targets


def test_default_targets_are_every_linear_in_the_blocks():
    arch = arch_by_name("wan22_5b")
    model = tiny()
    names = arch.lora_module_names(model, arch.default_targets, None)
    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    assert len(names) == len(set(names)) == 2 * len(PER_BLOCK)
    assert set(names) == {n for n in linears if n.startswith("blocks.")} == \
        {f"blocks.{i}.{m}" for i in range(2) for m in PER_BLOCK}
    assert not any(n.startswith(("text_embedding", "time_embedding", "time_projection", "head")) for n in names)
    assert set(arch.target_groups) == set(arch.GROUPS) and all(" " in v for v in arch.target_groups.values())
    assert arch.lora_module_names(model, ["q"], [1]) == ["blocks.1.self_attn.q", "blocks.1.cross_attn.q"]
    assert arch.lora_module_names(model, ["ffn_down"], [0]) == ["blocks.0.ffn.2"]
    # train_text_embedder: the text projection's two Linears as well (they are not a block: lora_blocks leaves them)
    with_text = arch.lora_module_names(model, ["q"], [1], include_text_embedder=True)
    assert with_text == ["blocks.1.self_attn.q", "blocks.1.cross_attn.q", "text_embedding.0", "text_embedding.2"]
    assert arch.param_group_of("text_embedding.0") == "text"
    assert arch.param_group_of("blocks.0.cross_attn.q") == "attn" and arch.param_group_of("blocks.0.ffn.0") == "mlp"


def test_run_plan_counts_the_300_linears_of_the_5b():
    from rulztrainer.runplan import FAMILY_MODEL, target_shapes

    assert FAMILY_MODEL["wan22_5b"] == ("wan22", "Wan22Transformer")  # (no third element: it is constructor kwargs)
    shapes = target_shapes("wan22_5b", tuple(ARCH_DEFAULT_TARGETS["wan22_5b"]))
    assert len(shapes) == 300
    assert shapes.count((3072, 3072)) == 240 and shapes.count((14336, 3072)) == 30 and shapes.count((3072, 14336)) == 30
    assert len(target_shapes("wan22_5b", ("q",), "0-9")) == 20
    assert len(target_shapes("wan22_5b", ("q",), "", True)) == 62  # + text_embedding.0 / .2


def test_text_embedder_lora_trains():
    arch = arch_by_name("wan22_5b")
    model = tiny()
    names = arch.lora_module_names(model, ["q"], None, include_text_embedder=True)
    injected = inject_lora(model, 2, 2, ["q"], names=names)
    for module in injected.values():
        torch.nn.init.normal_(module.lora_up.weight, std=0.05)
    model(torch.randn(1, 4, 4, 4), torch.tensor([500.]), torch.randn(1, 8, 32)).pow(2).mean().backward()
    assert all(m.lora_down.weight.grad.abs().sum() > 0 for m in injected.values())
    exported = export_state_dict(injected, fmt=arch.lora_format)
    assert "diffusion_model.text_embedding.0.lora_down.weight" in exported  # ComfyUI's Wan key names


@pytest.mark.parametrize("kind,dora", [("lora", True), ("lokr", False), ("lokr", True), ("oft", False)])
def test_adapter_kinds_train_on_the_blocks(kind, dora):
    arch = arch_by_name("wan22_5b")
    model = tiny().requires_grad_(False)
    names = arch.lora_module_names(model, arch.default_targets, None)
    injected = inject_lora(model, 4, 4.0, arch.default_targets, names=names, kind=kind, factor=4, block=8, dora=dora)
    assert set(injected) == set(names)
    model(torch.randn(1, 4, 4, 4), torch.tensor([500.]), torch.randn(1, 8, 32)).pow(2).mean().backward()
    # the parameter each kind starts training from (the other side starts at zero: no gradient through it yet)
    main = {"lora": "lora_up.weight", "lokr": "lokr_w2", "oft": "oft_blocks"}[kind]
    for name, module in injected.items():
        params = dict(module.named_parameters())
        assert params[main].grad is not None and float(params[main].grad.abs().sum()) > 0, name
        if dora:
            assert float(params["dora_scale"].grad.abs().sum()) > 0, name
    assert export_state_dict(injected, fmt=arch.lora_format)


def test_fine_tune_windows_on_the_block_linears():
    from rulztrainer import finetune as FT

    arch = arch_by_name("wan22_5b")
    model = tiny().requires_grad_(False)
    names = arch.lora_module_names(model, arch.default_targets, None)
    ft = FT.FineTuner(model, names, "cpu")
    ft.plan(10 ** 9, 10)
    params = ft.activate(0)
    assert len(params) == len(names)
    model(torch.randn(1, 4, 4, 4), torch.tensor([500.]), torch.randn(1, 8, 32)).pow(2).mean().backward()
    assert all(p.grad is not None for p in params)


# ---------------------------------------------------------------- what the port supports (capabilities)


def test_checkpointing_gives_the_same_gradients_and_hooks_exist():
    arch = arch_by_name("wan22_5b")
    model = tiny(3)
    assert model.layers is model.blocks and model.split_tail_modules() == [model.head]
    assert arch.compile_blocks(model) == list(model.blocks)
    names = arch.lora_module_names(model, arch.default_targets, None)
    injected = inject_lora(model, 2, 2.0, arch.default_targets, names=names)
    for module in injected.values():
        torch.nn.init.normal_(module.lora_up.weight, std=0.05)
    model.train()
    x, text = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 6, 32)
    grads = []
    for ckpt in (False, True):
        model.gradient_checkpointing = ckpt
        model.zero_grad()
        model(x, torch.tensor([600.0]), text).pow(2).mean().backward()
        grads.append([m.lora_down.weight.grad.clone() for m in injected.values()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))
    assert all(g.abs().sum() > 0 for g in grads[0])  # every target reaches the output


def test_alignment_taps_on_stills_and_none_on_clips():
    from rulztrainer.alignment import AttnTap, Taps, attention_module, model_dim

    model = tiny(4).eval()
    assert model_dim(model) == 32 and attention_module(model.blocks[1]) is model.blocks[1].cross_attn
    taps = Taps(hidden_layers=(1,), attn_layers=(1,))
    model._rz_taps = taps
    model.blocks[1].cross_attn._rz_tap = AttnTap(taps, 1)
    taps.begin([[1, 2], [0]])
    with torch.no_grad():
        model(torch.randn(2, 4, 4, 6), torch.tensor([500.0, 500.0]), torch.randn(2, 7, 32))
    # the latent cells (4 x 6), each 2 x 2 token's state and query on its four cells
    assert taps.hidden[1][0].shape == (4 * 6, 32) and taps.attn[1][1].shape == (4 * 6, 7)
    assert torch.allclose(taps.attn[1][1].sum(-1), torch.ones(24), atol=1e-5)
    taps.end()
    taps.begin([[1, 2]])
    with torch.no_grad():  # a clip: the taps are off (alignment, maps and Keel's face gain train on stills only)
        model(torch.randn(1, 4, 3, 4, 6), torch.tensor([500.0]), torch.randn(1, 7, 32))
    assert taps.hidden == {} and taps.attn == {}
    taps.end()


@pytest.mark.parametrize("hw", [(32, 32), (32, 64), (8, 8)])  # 512 px; 512 x 1024 (512 tokens: the text's count); 128
def test_face_tap_and_hull_reach_the_image_layers_and_never_the_text(hw):
    from rulztrainer import alignment as A
    from rulztrainer import lora as L

    arch = arch_by_name("wan22_5b")
    model = tiny(5)
    names = arch.lora_module_names(model, arch.default_targets, None, include_text_embedder=True)
    injected = L.inject_lora(model, 2, 2, arch.default_targets, names=names)
    model.train()
    model._rz_taps = taps = A.Taps()
    rev = {m.lora_up.weight: n for n, m in injected.items()}
    h, w = hw
    x, text = torch.randn(1, 4, h, w), torch.randn(1, 512, 32)
    face = torch.zeros(h, w, dtype=torch.bool)
    face[: h // 2, : w // 2] = True
    got = {}
    L.arm_face_tap(injected, [face.flatten()], lambda: taps.layout,
                   lambda p, ef, et: got.__setitem__(rev[p], (float(ef), float(et))))
    taps.begin([[]], attention=False)
    model(x, torch.tensor([300.0]), text).float().pow(2).mean().backward()
    assert taps.layout["tokens"] == (h // 2, w // 2, 2, 2, h, w)  # + the cells before any padding
    taps.end()
    L.disarm_face_tap(injected)
    text_side = {n for n in injected if ".cross_attn.k" in n or ".cross_attn.v" in n or n.startswith("text_embedding")}
    assert len(text_side) == 2 * 2 + 2
    assert set(got) == set(injected) - text_side  # every image-stream layer once, no text layer
    assert all(0 < ef < et for ef, et in got.values())
    # Hull: the region gains land on the image-stream layers' tokens only
    extra = torch.zeros(h * w)
    extra[: h * w // 2] = 1.0  # the top half of the cells
    arm = L.HullArm([extra], [face.flatten()], lambda: taps.layout, lambda *a: None)
    seen = {}
    for name, m in injected.items():
        m.hull_arm = arm
    real = L.HullArm.tokens

    def spy(self, t):
        out = real(self, t)
        seen.setdefault(t.shape[1], set()).add(out is not None)
        return out
    try:
        L.HullArm.tokens = spy
        taps.begin([[]], attention=False)
        model(x, torch.tensor([300.0]), text).float().pow(2).mean().backward()
        taps.end()
    finally:
        L.HullArm.tokens = real
        L.arm_hull(injected, None)
    assert seen == {h * w // 4: {True}}  # the text layers never asked (512 tokens at 512 x 1024 included)
    gains, face_tokens = next(iter(arm.cache.values()))
    assert gains.shape == (1, h * w // 4) and torch.equal(gains[0], (torch.arange(h * w // 4) < h * w // 8).float())
    assert int(face_tokens.sum()) == (h // 4) * (w // 4)


def test_cells_pool_onto_tokens():
    from rulztrainer import lora as L

    grid = (2, 3, 2, 2)  # 2 x 3 tokens of 2 x 2 cells: 4 x 6 cells
    cells = torch.zeros(4, 6, dtype=torch.bool)
    cells[0, 0] = cells[3, 5] = True
    assert L.cells_to_tokens(cells.flatten(), grid, "any").tolist() == [True, False, False, False, False, True]
    gains = torch.zeros(4, 6)
    gains[0, 0], gains[1, 1] = 1.0, 3.0
    assert L.cells_to_tokens(gains.flatten(), grid, "mean")[0] == 1.0
    assert L.cells_to_tokens(torch.zeros(10), grid, "mean") is None
    flat = cells.flatten()
    assert L.cells_to_tokens(flat, None, "any") is flat  # no grid: the cells are the tokens
    lay = {"img": (0, 24), "tokens": grid}
    assert L.image_span(lay, 6) == (0, 6, grid) and L.image_span(lay, 5) is None
    assert L.image_span({"img": (0, 24)}, 24) == (0, 24, None)  # a 1x1-patch family: unchanged
    assert L.image_span({"img": (0, 24)}, 6) is None and L.image_span({"img": (2, 24)}, 30) == (2, 24, None)


def test_odd_grid_masks_are_padded_as_the_model_pads_its_latents():
    from rulztrainer import alignment as A
    from rulztrainer import lora as L

    # unit: a 5 x 7 cell map on the 3 x 4 token grid of its circularly padded 6 x 8 cells
    cells = torch.zeros(5, 7, dtype=torch.bool)
    cells[0, 0] = True  # wraps into the padded last row and column too
    pooled = L.cells_to_tokens(cells.flatten(), (3, 4, 2, 2, 5, 7), "any").reshape(3, 4)
    assert pooled[0, 0] and pooled[2, 3] and int(pooled.sum()) == 4  # row 0 + col 0 wrap into the last token row/col
    assert L.cells_to_tokens(cells.flatten(), (3, 4, 2, 2), "any") is None  # without the cell size: not that grid
    # end to end: Keel's face tap and Hull's gains reach the image layers on an odd grid (a probe or reward size)
    arch = arch_by_name("wan22_5b")
    model = tiny(5)
    names = arch.lora_module_names(model, arch.default_targets, None, include_text_embedder=True)
    injected = L.inject_lora(model, 2, 2, arch.default_targets, names=names)
    model.train()
    model._rz_taps = taps = A.Taps()
    rev = {m.lora_up.weight: n for n, m in injected.items()}
    h, w = 9, 11
    face = torch.zeros(h, w, dtype=torch.bool)
    face[:4, :5] = True
    got = {}
    x, text = torch.randn(1, 4, h, w), torch.randn(1, 512, 32)
    L.arm_face_tap(injected, [face.flatten()], lambda: taps.layout,
                   lambda p, ef, et: got.__setitem__(rev[p], (float(ef), float(et))))
    taps.begin([[]], attention=False)
    model(x, torch.tensor([300.0]), text).float().pow(2).mean().backward()
    taps.end()
    L.disarm_face_tap(injected)
    # Hull on its own pass (an armed Hull layer takes Hull's backward, as in training)
    arm = L.HullArm([torch.ones(h * w)], [face.flatten()], lambda: taps.layout, lambda *a: None)
    L.arm_hull(injected, arm)
    taps.begin([[]], attention=False)
    model(x, torch.tensor([300.0]), text).float().pow(2).mean().backward()
    taps.end()
    L.arm_hull(injected, None)
    text_side = {n for n in injected if ".cross_attn.k" in n or ".cross_attn.v" in n or n.startswith("text_embedding")}
    assert set(got) == set(injected) - text_side  # not a silent no-op on the padded grid
    gains, face_tokens = next(iter(arm.cache.values()))
    assert gains.shape == (1, 5 * 6) and face_tokens is not None and int(face_tokens.sum()) > 0


def test_odd_latent_grids_pad_and_crop_as_pan2_does():
    model = tiny(6).eval()
    text = torch.randn(1, 7, 32)
    with torch.no_grad():  # (even grids against diffusers: test_wan22_model.test_reference, unchanged at 1e-5)
        for shape in ((1, 4, 5, 7), (1, 4, 39, 26), (1, 4, 3, 5, 7)):  # 39 cells: probe_body_size(512)'s 624 px
            x = torch.randn(*shape)
            out = model(x, torch.tensor([400.0]), text)
            assert out.shape == x.shape and torch.isfinite(out).all()
        # an odd grid is its circular padding's output, cropped
        odd = torch.randn(1, 4, 5, 7)
        padded = torch.nn.functional.pad(odd, (0, 1, 0, 1), mode="circular")
        torch.testing.assert_close(model(odd, torch.tensor([400.0]), text),
                                   model(padded, torch.tensor([400.0]), text)[..., :5, :7])


def test_model_split_places_blocks_and_head():
    from rulztrainer.multigpu import apply_assignment

    model = tiny(5).eval()
    x, text = torch.randn(1, 4, 4, 4), torch.randn(1, 5, 32)
    with torch.no_grad():
        want = model(x, 300.0, text)
        apply_assignment(model, ["cpu", "cpu"])
        assert model.split_devices == ["cpu"]
        assert torch.allclose(model(x, 300.0, text), want)


@pytest.mark.parametrize("fmt", ["int8_convrot", "nvfp4"])
def test_quantized_blocks(fmt):
    from rulztrainer.moss import single_file as sf

    model = tiny(6).eval()
    x, text = torch.randn(1, 4, 4, 4), torch.randn(1, 5, 32)
    with torch.no_grad():
        want = model(x, 300.0, text)
    with torch.device("meta"):
        quantized = Wan22Transformer.from_config(model.config)
    sf.install_state(quantized, {k: v.clone() for k, v in model.state_dict().items()}, fmt, torch.float32,
                     min_dim=16, quant_filter=W.QUANT_FILTER)
    for module in quantized.modules():
        if isinstance(module, Q.QuantLinear):
            module.int8_matmul = module.nvfp4_matmul = False  # the CPU path: dequantize per forward
    assert isinstance(quantized.blocks[0].self_attn.q, Q.QuantLinear)
    assert quantized.blocks[1].ffn[2].fmt == ("int8" if fmt == "int8_convrot" else fmt)  # (convrot quantizes to int8)
    assert not isinstance(quantized.text_embedding[0], Q.QuantLinear) and not isinstance(quantized.head.head,
                                                                                         Q.QuantLinear)
    with torch.no_grad():
        got = quantized(x, 300.0, text)
    assert float((got - want).norm() / want.norm()) < (0.05 if fmt == "int8_convrot" else 0.3)


def test_capabilities_are_pan2s_with_the_text_length_ignored():
    family = "wan22_5b"
    rules = caps.rules_for(family)
    assert not set(caps.FRAME_KEYS) & set(rules)  # a video family: clips train and render
    assert set(rules) == set(caps.rules_for("pan2")) | {"max_token_length"}
    assert rules["max_token_length"].ignored and "512" in caps.reason(family, "max_token_length")
    assert caps.violations(family, TrainConfig(model_arch=family)) == {}
    assert caps.violations(family, {"max_token_length": 77}) == {}  # ignored, not refused
    # what the port supports: none of these is refused (block swap, split, quant, compile, adapters, fine-tune, the
    # alignment / region features on stills, identity loss, likeness probes on clips)
    supported = dict(block_swap=12, multi_gpu="model_split", transformer_quant="nvfp4", sample_model_quant="int8",
                     text_encoder_quant="int8_convrot", network_type="lokr", dora=True, finetune=True,
                     train_text_embedder=True, attn_localize=True, id_align=True, body_align=True,
                     training_maps=True, optimizer="keel5_fb", keel_face_gain=0.5, id_loss_weight=0.2,
                     activation_offload=True, checkpoint_keep_blocks=4, resolution_shift=True, loss_type="mse",
                     train_frames=49, sample_frames=49, probe_frames=17, compile_model=True)
    assert set(supported) <= set(TrainConfig.__dataclass_fields__)
    assert caps.violations(family, supported) == {}
    assert caps.violations(family, {"network_type": "oft"}) == {}
    still_only = caps.clip_still_only(family)
    assert {"attn_localize", "id_align", "training_maps", "keel_face_gain", "id_loss_weight"} <= set(still_only)
    assert set(still_only) <= set(TrainConfig.__dataclass_fields__)
    assert caps.clip_still_only("pan2") == still_only and caps.clip_still_only("krea2") == {}
    assert caps.display_name(family) == "Wan 2.2 TI2V-5B"


# ---------------------------------------------------------------- single files


def _header_file(path, channels=48, blocks=30, image=False, diffusers=False, prefix="model.diffusion_model."):
    """A file with a Wan DiT's names and the shapes detection reads (tiny tensors otherwise)."""
    q = "attn1.to_q" if diffusers else "self_attn.q"
    state = {prefix + "patch_embedding.weight": torch.zeros(8, channels, 1, 2, 2)}
    state.update({f"{prefix}blocks.{i}.{q}.weight": torch.zeros(1, 1) for i in range(blocks)})
    if image:
        state[prefix + "img_emb.proj.1.weight"] = torch.zeros(1, 1)
    save_file(state, str(path))
    return path


def test_single_file_detection_and_refusals(tmp_path):
    good = _header_file(tmp_path / "wan2.2_ti2v_5B_fp16.safetensors")
    assert arch_from_transformer_file(str(good)) == "wan22_5b"
    plain = _header_file(tmp_path / "model.safetensors", diffusers=True, prefix="")  # no hint in the name
    assert arch_from_transformer_file(str(plain)) == "wan22_5b"
    assert guess_arch_name(TrainConfig(model_source="files", transformer_file=str(plain))) == "wan22_5b"
    # the variants are read as the Wan family (a typed path does not throw) and refused when loaded, by name
    for name, kw, words in (("wan2.1_t2v_1.3B.safetensors", dict(channels=16), "Wan 2.1"),
                            ("wan2.2_t2v_low_noise_14B.safetensors", dict(channels=16, blocks=40), "Wan 2.2 A14B"),
                            ("wan2.2_i2v_high_noise_14B.safetensors", dict(channels=36, blocks=40, image=True),
                             "an image variant")):
        path = _header_file(tmp_path / name, **kw)
        assert arch_from_transformer_file(str(path)) == "wan22_5b"
        with pytest.raises(ValueError, match=words):
            W.load_transformer_file(path, "cpu", quant="none")
    # not Wan at all: no claim (another family's file, or nothing)
    other = tmp_path / "other.safetensors"
    save_file({"patch_embedding.weight": torch.zeros(8, 48, 1, 2, 2), "x.weight": torch.zeros(1)}, str(other))
    assert arch_from_transformer_file(str(other)) is None


# ---------------------------------------------------------------- downloads


def test_download_plan_for_the_preset_and_the_comfy_files(monkeypatch, tmp_path):
    assert MODEL_PRESETS["Wan 2.2 TI2V-5B"] == REPO == W.REPO
    assert family_named_in(REPO) == "wan22_5b" and family_named_in("wan2.2_ti2v_5B_fp16.safetensors") == "wan22_5b"
    assert family_named_in("Wan-AI/Wan2.1-T2V-14B") is None
    # the last path part only, with "ti2v" or a word "5b": a 14B file whose name holds "a5b", or one in a 5B folder,
    # is not the 5B by name
    assert family_named_in("D:/models/wan2.2_t2v_14B_a5b3.safetensors") is None
    assert family_named_in("D:/Wan2.2-TI2V-5B/wan2.2_t2v_14B_fp16.safetensors") is None
    assert family_named_in(r"D:\models\Wan2.2-5B\\") == "wan22_5b"
    assert family_named_in("D:/x/wan2.2_ti2v_fp16.safetensors") == "wan22_5b"
    assert family_named_in("wan2.2_t2v_15b.safetensors") is None
    hf = TrainConfig(model_path=REPO, model_source="hf")
    assert hf.arch_name() == "wan22_5b" and CF.planned_downloads(hf) == []  # the folder comes whole (HF_PATTERNS)
    repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    files = TrainConfig(model_path=REPO, model_source="files")
    assert CF.planned_downloads(files) == [
        ("transformer_file", repo, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"),
        ("text_encoder_file", repo, "split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"),
        ("vae_file", repo, "split_files/vae/wan2.2_vae.safetensors")]  # no turbo LoRA, sampling LoRA or adapter
    for quant, file in (("bf16", "umt5_xxl_fp16"), ("fp8_scaled", "umt5_xxl_fp8_e4m3fn_scaled")):
        plan = CF.planned_downloads(TrainConfig(model_path=REPO, model_source="files", text_encoder_file_quant=quant))
        assert plan[1] == ("text_encoder_file", repo, f"split_files/text_encoders/{file}.safetensors")
    for bad in (dict(text_encoder_file_quant="nvfp4"), dict(model_file_quant="nvfp4")):
        with pytest.raises(ValueError, match="has"):
            CF.planned_downloads(TrainConfig(model_path=REPO, model_source="files", **bad))
    mine = TrainConfig(model_path=REPO, model_source="files", vae_file="mine.safetensors",
                       text_encoder_file="te.safetensors")
    assert [f for f, _, _ in CF.planned_downloads(mine)] == ["transformer_file"]

    fetched = []

    def fake(repo_id, file, name, progress=None):
        fetched.append((repo_id, file))
        return tmp_path / name

    monkeypatch.setattr("rulztrainer.downloads.ensure_hf_file", fake)
    done = CF.resolve_downloads(files)
    assert done.transformer_file == str(tmp_path / "wan2.2_ti2v_5B_fp16.safetensors")
    assert done.vae_file == str(tmp_path / "wan2.2_vae.safetensors") and len(fetched) == 3
    assert (done.turbo_lora, done.sample_lora, done.training_adapter) == ("", "", "")
    assert CF.resolve_downloads(hf).transformer_file == hf.transformer_file and len(fetched) == 3


# ---------------------------------------------------------------- defaults


def test_run_defaults():
    arch = arch_by_name("wan22_5b")
    d = family_run_defaults("wan22_5b")
    assert d == {"resolution": 640, "video_resolution": 0, "sample_width": 832, "sample_height": 480,
                 "sample_frames": 49, "lora_rank": 32, "lora_alpha": 32.0, "learning_rate": 1e-4}
    assert family_run_defaults("krea2") == {} and family_run_defaults("wan22_5b") is not family_run_defaults("wan22_5b")
    assert set(d) <= set(TrainConfig.__dataclass_fields__)
    assert 0.95 < d["resolution"] ** 2 / (832 * 480) < 1.05  # about 480p's area
    assert d["resolution"] % arch.size_multiple == 0 and arch.size_multiple == 32
    assert d["sample_width"] % 32 == 0 and d["sample_height"] % 32 == 0
    assert arch.snap_frames(d["sample_frames"]) == d["sample_frames"] == VIDEO_PRESET_FRAMES["wan22_5b"]
    assert video_data_preset("video", "wan22_5b")["train_frames"] == 49  # about 2 s at 24 fps
    assert (arch.default_sample_steps, arch.default_sample_cfg) == (40, 5.0)
    TrainConfig(model_arch="wan22_5b", **d, train_frames=49).validate()


def test_memory_estimates_match_the_5b():
    with torch.device("meta"):
        model = Wan22Transformer()
    params = sum(p.numel() for p in model.parameters())
    assert abs(params - WAN22_5B_PARAMS) / WAN22_5B_PARAMS < 0.03
    gb = WAN22_5B_MEMORY_GB["transformer"]
    assert abs(gb["bf16"] - params * 2 / 1e9) < 0.5 and abs(gb["int8"] - params / 1e9) < 0.5
    assert WAN22_5B_MEMORY_GB["text_encoder"] == {"bf16": 11.4, "fp8": 6.7, "int8": 5.7}
    assert WAN22_5B_MEMORY_GB["vae"] == 1.4


# ---------------------------------------------------------------- remote render


def test_render_hash_covers_the_pan2_code_wan_borrows():
    names = [p.relative_to(RR.PACKAGE).as_posix() for p in RR.render_sources("wan22_5b")]
    assert len(names) == len(set(names))
    assert {"wan22/model.py", "wan22/loading.py", "wan22/sampler.py", "pan2/loading.py", "pan2/model.py",
            "pan2/single_file.py", "pan2/wan22_vae_config.json"} <= set(names)
    pan2 = [p.relative_to(RR.PACKAGE).as_posix() for p in RR.render_sources("pan2")]
    assert not any(n.startswith("wan22/") or n.endswith(".json") for n in pan2)  # PAN 2's own hash is unchanged
    assert RR.render_hash("wan22_5b") != RR.render_hash("pan2")
    assert RR.render_hash("wan22_5b") == RR.render_hash("wan22_5b")


def test_render_hash_changes_with_the_borrowed_vae_code(monkeypatch, tmp_path):
    package = tmp_path / "rulztrainer"
    for rel in ("archs.py", "wan22/model.py", "pan2/loading.py", "pan2/wan22_vae_config.json", "krea2/model.py"):
        (package / rel).parent.mkdir(parents=True, exist_ok=True)
        (package / rel).write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(RR, "PACKAGE", package)
    before, krea = RR.render_hash("wan22_5b"), RR.render_hash("krea2")
    (package / "pan2" / "wan22_vae_config.json").write_text("{}\n", encoding="utf-8")
    assert RR.render_hash("wan22_5b") != before and RR.render_hash("krea2") == krea
    after = RR.render_hash("wan22_5b")
    (package / "pan2" / "loading.py").write_text("x = 2\n", encoding="utf-8")
    assert RR.render_hash("wan22_5b") != after
