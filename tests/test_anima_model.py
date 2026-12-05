"""Anima's DiT facade (rulztrainer/anima/model.py): the released files' tensor names, the latent layout, the text
context (zero-padded to 512 rows, attended unmasked), the timestep convention, checkpointing, and parity with
sd-scripts' own code on a tiny config (tests/fixtures/anima_golden.pt, made by make_anima_golden.py). CPU only."""
import json
import sys
import zlib
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.anima import model as M  # noqa: E402
from rulztrainer.anima import single_file as SF  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
TINY = dict(model_channels=48, num_blocks=2, num_heads=2, crossattn_emb_channels=16, adaln_lora_dim=8, max_img_h=64,
            max_img_w=64, max_frames=8, adapter_source_dim=12, adapter_model_dim=16, adapter_heads=2, adapter_layers=1,
            adapter_vocab=40)
LAT = (6, 8)  # the VAE's latent height, width: 3 x 4 patches of 2 x 2


def _seeded(name, shape):
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    return torch.randn(shape, generator=g) * 0.1 + (1.0 if "norm" in name else 0.0)


def _tiny(dtype=torch.float32, **kw):
    m = M.AnimaTransformer(**{**TINY, **kw})
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(_seeded(n, p.shape))
    return m.to(dtype).eval()


def _hidden(batch=2, seed=3, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 64, LAT[0] // 2, LAT[1] // 2, generator=g).to(dtype)


def _ctx(lens, seed=5, dim=16):
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randn(n, dim, generator=g) for n in lens]
    embeds = torch.zeros(len(lens), max(lens), dim)
    mask = torch.zeros(len(lens), max(lens), dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, :len(r)] = r
        mask[i, :len(r)] = True
    return embeds, mask


# ---------------------------------------------------------------- the released files


@pytest.mark.parametrize("name,blocks", [("anima_base_v1.0", 28), ("anima_turbo_v1.2", 28),
                                         ("anima_29b_preview_v1", 40)])
def test_facade_has_the_released_tensor_names(name, blocks):
    """Built on the meta device at the real config, the facade has exactly the file's tensors (prefix stripped), with
    the same shapes. The 2.9B preview also stores the RoPE's three constants, which the facade makes per forward."""
    header = json.loads((FIX / "anima" / f"{name}_header.json").read_text(encoding="utf-8"))["tensors"]
    want = {SF.strip_prefix(k): tuple(v["shape"]) for k, v in header.items() if "pos_embedder." not in k}
    assert M.block_count(header) == blocks
    assert SF.looks_like_anima(header)
    with torch.device("meta"):
        model = M.AnimaTransformer(num_blocks=blocks)
    got = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert got == want
    assert all(v["dtype"] == "BF16" for v in header.values())


def test_adapter_blocks_do_not_count_as_dit_blocks():
    assert M.block_count(["llm_adapter.blocks.5.mlp.0.weight", "net.llm_adapter.blocks.5.mlp.0.weight"]) == 0
    assert M.block_count({"net.blocks.0.mlp.layer1.weight": 1, "net.blocks.27.mlp.layer1.weight": 1}) == 28


def test_other_models_are_not_anima():
    assert not SF.looks_like_anima(["blocks.0.attn.q.weight", "x_embedder.proj.weight"])
    assert not SF.looks_like_anima(["net.x_embedder.proj.1.weight", "net.blocks.0.adaln_modulation_cross_attn.1.weight"])


def test_quantization_takes_only_the_blocks_attention_and_mlp():
    from rulztrainer.anima.loading import QUANT_FILTER

    for name in ("blocks.3.self_attn.q_proj", "blocks.0.cross_attn.output_proj", "blocks.27.mlp.layer1"):
        assert QUANT_FILTER(name), name
    for name in ("blocks.3.adaln_modulation_mlp.1", "blocks.3.adaln_modulation_self_attn.2", "x_embedder.proj.1",
                 "t_embedder.1.linear_1", "final_layer.linear", "final_layer.adaln_modulation.1",
                 "llm_adapter.blocks.0.cross_attn.q_proj", "llm_adapter.out_proj"):
        assert not QUANT_FILTER(name), name
    assert M.matches("blocks.3.self_attn.q_norm.weight", M.FULL_PRECISION)
    assert M.matches("llm_adapter.embed.weight", M.RESIDENT) and not M.matches("blocks.1.mlp.layer1", M.RESIDENT)


# ---------------------------------------------------------------- layout


def test_patchify_round_trip_and_house_order():
    x = torch.randn(2, 16, 6, 8)
    p = M.patchify(x)
    assert p.shape == (2, 64, 3, 4)
    assert torch.equal(M.unpatchify(p), x)
    assert p[0, 5 * 4 + 1 * 2 + 1, 2, 3] == x[0, 5, 2 * 2 + 1, 3 * 2 + 1]  # channel c * 4 + dy * 2 + dx
    assert M.patchify(x).dtype == x.dtype


def test_output_tokens_return_to_the_house_layout():
    """The final layer's patch features are ordered (dy, dx, c); the facade's output is the house order (c, dy, dx)."""
    img = torch.randn(2, 16, 6, 8)
    tokens = img.reshape(2, 16, 3, 2, 4, 2).permute(0, 2, 4, 3, 5, 1).reshape(2, 12, 64)
    assert torch.equal(M.tokens_to_house(tokens, 3, 4), M.patchify(img))


def test_input_channels_reach_the_patch_embedding_in_the_dits_order():
    """The facade's unpatchify + (c, dy, dx) patch embedding equals the Linear applied to the house channels in order
    (the 4 padding-mask features last)."""
    m = _tiny()
    hidden = _hidden(1)
    lat = M.unpatchify(hidden).unsqueeze(2)
    lat = torch.cat([lat, torch.zeros_like(lat[:, :1])], dim=1)
    x = m.x_embedder(lat).reshape(1, 12, -1)
    feats = torch.cat([hidden.permute(0, 2, 3, 1).reshape(1, 12, 64), torch.zeros(1, 12, 4)], dim=-1)
    assert torch.allclose(x, m.x_embedder.proj[1](feats), atol=1e-6)


def test_rope_axes():
    rope = M.VideoRopePosition3DEmb(head_dim=24, len_h=8, len_w=8, len_t=4)
    em = rope(1, 3, 4, "cpu")  # head 24: dim_h = dim_w = 8, dim_t = 8; the original's order [t, h, w, t, h, w]
    assert em.shape == (12, 1, 1, 24) and em.dtype == torch.float32
    e = em[:, 0, 0].reshape(3, 4, 24)
    assert torch.allclose(e[2, 1, 4], torch.tensor(2.0))  # the first h angle is the row index (frequency 1)
    assert torch.allclose(e[2, 1, 8], torch.tensor(1.0))  # the first w angle is the column index
    assert torch.equal(e[..., :12], e[..., 12:])  # the angles repeat for the rotate-half pairing
    assert torch.all(e[..., :4] == 0)  # one frame: no temporal angle
    with pytest.raises(ValueError):
        rope(1, 9, 4, "cpu")


# ---------------------------------------------------------------- forward


def test_forward_shape_dtype_and_scalar_vs_vector_timestep():
    m = _tiny()
    hidden = _hidden()
    emb, mask = _ctx([5, 9])
    with torch.no_grad():
        a = m(hidden, 400.0, emb, mask)
        b = m(hidden, torch.tensor([400.0, 400.0]), emb, mask)
    assert a.shape == hidden.shape and a.dtype == hidden.dtype
    assert torch.equal(a, b)
    assert torch.isfinite(a).all()


def test_mask_none_means_every_row_valid():
    m = _tiny()
    emb, _ = _ctx([7, 7])
    with torch.no_grad():
        assert torch.equal(m(_hidden(), 300.0, emb), m(_hidden(), 300.0, emb, torch.ones(2, 7, dtype=torch.bool)))


def test_batch_of_different_caption_lengths_equals_each_alone():
    m = _tiny()
    hidden = _hidden()
    emb, mask = _ctx([5, 11])
    t = torch.tensor([250.0, 800.0])
    with torch.no_grad():
        both = m(hidden, t, emb, mask)
        for i, n in enumerate((5, 11)):
            alone = m(hidden[i:i + 1], t[i:i + 1], emb[i:i + 1, :n], mask[i:i + 1, :n])
            assert torch.allclose(both[i:i + 1], alone, atol=1e-5), (i, (both[i:i + 1] - alone).abs().max())


def test_masked_rows_are_ignored_and_valid_rows_are_gathered_in_order():
    """Garbage in masked rows never reaches the DiT, whichever rows are masked."""
    m = _tiny()
    hidden = _hidden(1)
    emb, _ = _ctx([6])
    mask = torch.tensor([[True, True, False, True, False, True]])
    noisy = emb.clone()
    noisy[0, 2] = 99.0
    noisy[0, 4] = -50.0
    packed = emb[:, mask[0]]
    with torch.no_grad():
        assert torch.equal(m(hidden, 500.0, noisy, mask), m(hidden, 500.0, packed))


def test_the_zero_padding_rows_take_part_in_attention():
    """The DiT has no cross-attention mask: a short context is the same as the full 512 rows with zeros after it, and not
    the same as attending to its rows alone."""
    m = _tiny()
    hidden = _hidden(1)
    emb, mask = _ctx([6])
    padded = torch.zeros(1, M.TEXT_ROWS, 16)
    padded[:, :6] = emb
    with torch.no_grad():
        short = m(hidden, 500.0, emb, mask)
        full = m(hidden, 500.0, padded)
        # only the valid rows, no padding rows in the softmax: patch the context length the model pads to
        saved = M.TEXT_ROWS
        try:
            M.TEXT_ROWS = 6
            tight = m(hidden, 500.0, emb, mask)
        finally:
            M.TEXT_ROWS = saved
    assert torch.equal(short, full)
    assert not torch.allclose(short, tight, atol=1e-4)


def test_more_than_512_rows_is_refused():
    m = _tiny()
    with pytest.raises(ValueError, match="512"):
        m(_hidden(1), 500.0, torch.randn(1, 513, 16))
    # 513 rows of which 512 are valid is fine
    mask = torch.ones(1, 513, dtype=torch.bool)
    mask[0, -1] = False
    with torch.no_grad():
        assert m(_hidden(1), 500.0, torch.randn(1, 513, 16), mask).shape == (1, 64, 3, 4)


def test_input_validation():
    m = _tiny()
    with pytest.raises(ValueError):
        m(torch.randn(1, 32, 3, 4), 500.0, torch.randn(1, 4, 16))
    with pytest.raises(ValueError):
        m(_hidden(1), 500.0, torch.randn(1, 4, 8))
    with pytest.raises(TypeError):
        M.AnimaTransformer(nope=1)
    with pytest.raises(ValueError):
        M.AnimaTransformer(**TINY, use_adaln_lora=False)
    assert M.AnimaTransformer(**TINY, use_adaln_lora=True).config["use_adaln_lora"] is True


def test_timestep_is_sigma_over_1000():
    """The model reads sigma in [0, 1] (sd-scripts divides its 0..1000 timesteps by 1000; Fizgig passes sigma): 500 in the
    trainer's units is 0.5 at the sinusoid."""
    m = _tiny()
    seen = []
    m.t_embedder[0].register_forward_hook(lambda mod, args, out: seen.append(args[0].clone()))
    with torch.no_grad():
        m(_hidden(2), 500.0, _ctx([4, 4])[0])
        m(_hidden(2), torch.tensor([200.0, 800.0]), _ctx([4, 4])[0])
    assert torch.allclose(seen[0], torch.full((2, 1), 0.5))
    assert torch.allclose(seen[1], torch.tensor([[0.2], [0.8]]))


def test_matches_sd_scripts():
    """sd-scripts' own Anima.forward_mini_train_dit (commit 88ff6b5), tiny config, fp32: the same output for two rows with
    sigmas 0.37 and 0.91 and captions of 16 and 9 rows (each zero-padded to 512 there)."""
    gold = torch.load(FIX / "anima_golden.pt", weights_only=True)
    m = _tiny()
    g = torch.Generator().manual_seed(7)
    lat = torch.randn(2, 16, 1, *LAT, generator=g)
    ctx = torch.randn(2, 16, 16, generator=g)
    hidden = M.patchify(lat[:, :, 0])
    with torch.no_grad():
        for i, (sigma, n) in enumerate(zip((0.37, 0.91), (16, 9))):
            out = m(hidden[i:i + 1], sigma * 1000.0, ctx[i:i + 1, :n])
            assert torch.allclose(out, gold["out"][i:i + 1], atol=2e-5), (i, (out - gold["out"][i:i + 1]).abs().max())


def test_adapter_matches_sd_scripts():
    """sd-scripts' LLMAdapter + _preprocess_text_embeds (commit 88ff6b5) on a tiny config: two captions with padding on
    both sides, the masked rows zeroed."""
    gold = torch.load(FIX / "anima_golden.pt", weights_only=True)
    adapter = M.LLMAdapter(12, 16, 16, 1, 2, vocab_size=40).eval()
    with torch.no_grad():
        for n, p in adapter.named_parameters():
            p.copy_(_seeded("llm_adapter." + n, p.shape))
    g = torch.Generator().manual_seed(11)
    qwen = torch.randn(2, 9, 12, generator=g)
    ids = torch.randint(0, 40, (2, 7), generator=g)
    t5_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3])
    q_mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4])
    with torch.no_grad():
        ctx = M.adapter_context(adapter, qwen, q_mask, ids, t5_mask)
    assert torch.allclose(ctx, gold["adapter_out"], atol=2e-5), (ctx - gold["adapter_out"]).abs().max()
    assert torch.all(ctx[1, 4:] == 0)


def test_bf16_forward():
    m = _tiny(torch.bfloat16)
    emb, mask = _ctx([5, 9])
    with torch.no_grad():
        out = m(_hidden(dtype=torch.bfloat16), 600.0, emb.bfloat16(), mask)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()


def test_skip_layers():
    m = _tiny()
    hidden, (emb, mask) = _hidden(1), _ctx([5])
    with torch.no_grad():
        full = m(hidden, 500.0, emb, mask)
        skipped = m(hidden, 500.0, emb, mask, skip_layers=[1])
        none = m(hidden, 500.0, emb, mask, skip_layers=[0, 1])
    assert not torch.allclose(full, skipped) and not torch.allclose(skipped, none)


def test_layers_is_blocks_and_not_registered_twice():
    m = _tiny()
    assert m.layers is m.blocks and len(m.layers) == 2
    assert "layers" not in dict(m.named_children())
    assert m.split_tail_modules() == [m.final_layer]
    assert m.latent_channels == 64 and m.text_dim == 16 and m.gradient_checkpointing is False
    assert M.AnimaTransformer.from_config({**TINY, "junk": 1}).config["num_blocks"] == 2


def test_gradient_flows_into_block_linears_with_checkpointing():
    m = _tiny()
    m.requires_grad_(False)
    linears = [mod for name, mod in m.blocks.named_modules() if isinstance(mod, torch.nn.Linear)]
    for lin in linears:
        lin.weight.requires_grad_(True)
    m.train()
    m.gradient_checkpointing = True
    hidden, (emb, mask) = _hidden(2), _ctx([5, 9])
    out = m(hidden, torch.tensor([300.0, 700.0]), emb, mask)
    out.pow(2).mean().backward()
    assert len(linears) == 2 * (4 + 4 + 2 + 6)  # self-attn, cross-attn, mlp, three modulation MLPs of two Linears
    missing = [i for i, lin in enumerate(linears) if lin.weight.grad is None or not lin.weight.grad.abs().sum() > 0]
    assert not missing
    # and the same gradients without checkpointing
    ref = [lin.weight.grad.clone() for lin in linears]
    for lin in linears:
        lin.weight.grad = None
    m.gradient_checkpointing = False
    m(hidden, torch.tensor([300.0, 700.0]), emb, mask).pow(2).mean().backward()
    assert all(torch.allclose(a, lin.weight.grad, atol=1e-6) for a, lin in zip(ref, linears))


def test_kept_blocks_skip_the_checkpoint():
    """A block flagged keep_activations (rulztrainer.checkpointing) runs without the checkpoint: no recompute, the same
    gradient."""
    m = _tiny()
    m.requires_grad_(False)
    w = m.blocks[0].mlp.layer1.weight.requires_grad_(True)
    m.train()
    m.gradient_checkpointing = True
    calls = []
    m.blocks[0].mlp.register_forward_hook(lambda mod, args, out: calls.append(1))
    hidden, (emb, mask) = _hidden(1), _ctx([4])
    m(hidden, 500.0, emb, mask).pow(2).mean().backward()
    assert len(calls) == 2  # the forward and the recompute
    ref, calls[:] = w.grad.clone(), []
    w.grad = None
    m.blocks[0].keep_activations = True
    m(hidden, 500.0, emb, mask).pow(2).mean().backward()
    assert len(calls) == 1 and torch.allclose(w.grad, ref, atol=1e-6)


# ---------------------------------------------------------------- the adapter


def test_adapter_context_zeroes_masked_rows():
    m = _tiny()
    g = torch.Generator().manual_seed(2)
    qwen = torch.randn(2, 9, 12, generator=g)
    ids = torch.randint(0, 40, (2, 7), generator=g)
    t5_mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3])
    q_mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4])
    with torch.no_grad():
        ctx = m.adapter_context(qwen, q_mask, ids, t5_mask)
        raw = m.llm_adapter(qwen, ids, target_attention_mask=t5_mask, source_attention_mask=q_mask)
    assert ctx.shape == (2, 7, 16)
    assert torch.all(ctx[1, 4:] == 0) and torch.all(ctx[0] == raw[0])
    assert torch.equal(ctx[1, :4], raw[1, :4]) and ctx[1, :4].abs().sum() > 0
    with torch.no_grad():  # without a target mask nothing is zeroed
        assert torch.equal(m.adapter_context(qwen, None, ids), m.llm_adapter(qwen, ids))


def test_adapter_masks_keep_a_padded_row_equal_to_the_row_alone():
    m = _tiny()
    g = torch.Generator().manual_seed(4)
    qwen = torch.randn(1, 9, 12, generator=g)
    ids = torch.randint(0, 40, (1, 7), generator=g)
    padded_q = torch.cat([qwen, torch.randn(1, 3, 12, generator=g)], dim=1)
    padded_ids = torch.cat([ids, torch.zeros(1, 2, dtype=torch.long)], dim=1)
    with torch.no_grad():
        alone = m.adapter_context(qwen, None, ids)
        padded = m.adapter_context(padded_q, torch.tensor([[1] * 9 + [0] * 3]), padded_ids,
                                   torch.tensor([[1] * 7 + [0] * 2]))
    assert torch.allclose(alone, padded[:, :7], atol=1e-5)
    assert torch.all(padded[:, 7:] == 0)


# ---------------------------------------------------------------- alignment taps


class _Taps:
    armed = True

    def __init__(self):
        self.layouts, self.hidden = [], []

    def set_layout(self, sample, img, txt, mask=None):
        self.layouts.append((sample, img, txt, mask))

    def record_hidden(self, layer, tokens):
        self.hidden.append((layer, tuple(tokens.shape)))


def test_alignment_hooks():
    m = _tiny()
    taps = _Taps()
    m._rz_taps = taps
    seen = []
    # the trainer sets the tap on alignment.attention_module(block), which is the block itself here (it has neither
    # `cross_attention` nor `attn`): the block hands it to its cross-attention, and never to the self-attention
    m.blocks[1]._rz_tap = lambda q, k: seen.append((tuple(q.shape), tuple(k.shape)))
    emb, mask = _ctx([5, 9])
    with torch.no_grad():
        m(_hidden(2), 500.0, emb, mask)
    (sample, img, txt, valid), = taps.layouts
    assert (sample, img, txt) == (0, (0, 12), (0, 512))
    assert valid.shape == (2, 512) and valid.sum(1).tolist() == [5, 9] and valid[1, :9].all()
    assert taps.hidden == [(0, (2, 12, 48)), (1, (2, 12, 48))]
    assert seen == [((2, 2, 12, 24), (2, 2, 512, 24))]


def test_rope_is_not_a_buffer_so_meta_models_need_no_fixup():
    with torch.device("meta"):
        m = M.AnimaTransformer(**TINY)
    assert not [n for n, _ in m.named_buffers() if n.startswith("pos_embedder")]
    assert m.state_dict().keys() == {k: 0 for k in m.state_dict()}.keys()
