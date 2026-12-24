"""Memory held longer or wider than needed around the encoders and VAEs: text encoder states no feature reads, a
still's causal VAE features, a clip's float copies while it is read, queued and decoded, and H3's rows before their
concatenation. Each has a check of what is alive and one that the numbers are what they were. CPU only."""
import contextlib
import inspect
import json
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import familycommon as FC  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")


class Live(TorchDispatchMode):
    """The bytes of the storages made while it is on that are still alive, and their peak."""

    def __init__(self):
        super().__init__()
        self.now = self.peak = 0
        self.seen: set = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                storage = t.untyped_storage()
                key, n = storage._cdata, storage.nbytes()
                if key not in self.seen:
                    self.seen.add(key)
                    self.now += n
                    self.peak = max(self.peak, self.now)
                    weakref.finalize(storage, self._gone, key, n)
        return out

    def _gone(self, key, n):
        self.seen.discard(key)
        self.now -= n


def held(ref) -> bool:
    return ref() is not None


# ---------------------------------------------------------------- the text encoder states a family reads


ROPE = {"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [2, 1, 1], "mrope_interleaved": True}
SMALL = dict(vocab_size=128, hidden_size=16, intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
             head_dim=8)


def _qwen3(layers):
    return transformers.Qwen3Model(transformers.Qwen3Config(**SMALL, num_hidden_layers=layers,
                                                            max_window_layers=layers))


def _qwen3vl_text(layers):
    return transformers.Qwen3VLTextModel(transformers.Qwen3VLTextConfig(**SMALL, num_hidden_layers=layers,
                                                                        rope_parameters=ROPE))


def _qwen3vl(layers):
    """The language model beside its vision tower, two of whose layers are added into decoder layers 0 and 1."""
    vision = dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=16, num_position_embeddings=16,
                  deepstack_visual_indexes=[0, 1])
    return transformers.Qwen3VLModel(transformers.Qwen3VLConfig(
        text_config=dict(**SMALL, num_hidden_layers=layers, rope_parameters=ROPE), vision_config=vision,
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123))


def _mistral(layers):
    return transformers.MistralModel(transformers.MistralConfig(**SMALL, num_hidden_layers=layers))


def _gemma3(layers):
    return transformers.Gemma3TextModel(transformers.Gemma3TextConfig(**SMALL, num_hidden_layers=layers))


def _encoder(make, layers=4, norm=True):
    torch.manual_seed(0)
    model = make(layers)
    with torch.no_grad():
        for p in model.parameters():  # beyond the init, so the final norm's weight is not all ones
            p.add_(torch.randn_like(p) * 0.05)
    if not norm:
        model.norm = torch.nn.Identity()
    return model.eval().requires_grad_(False)


def _padded_batch():
    ids = torch.randint(3, 100, (3, 9), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    mask[0, 5:] = 0  # right-padded rows, and one left-padded
    mask[1, :2] = 0
    return ids, mask


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("make", [_qwen3, _qwen3vl_text, _mistral, _gemma3])
def test_selected_states_are_the_ones_transformers_collects(make, norm, dtype):
    model = _encoder(make, norm=norm).to(dtype)
    ids, mask = _padded_batch()
    want = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    assert len(want) == 5
    got = FC.select_hidden_states(model, (1, 2, 3, 4), input_ids=ids, attention_mask=mask, use_cache=False)
    assert sorted(got) == [1, 2, 3, 4] and all(torch.equal(got[i], want[i]) for i in got)
    assert list(FC.select_hidden_states(model, (2,), input_ids=ids, attention_mask=mask)) == [2]
    with_embeddings = FC.select_hidden_states(model, (0, 3), input_ids=ids, attention_mask=mask)
    assert torch.equal(with_embeddings[0], want[0]) and torch.equal(with_embeddings[3], want[3])


@torch.no_grad()
def test_selected_states_with_a_picture_in_the_prompt():
    model = _encoder(_qwen3vl, layers=6)
    ids = torch.tensor([[5, 122] + [120] * 4 + [123, 7, 8]])
    inputs = dict(input_ids=ids, pixel_values=torch.randn(16, 3 * 2 * 16 * 16),
                  image_grid_thw=torch.tensor([[1, 4, 4]]), mm_token_type_ids=(ids == 120).int(), use_cache=False)
    want = model(**inputs, output_hidden_states=True).hidden_states
    got = FC.select_hidden_states(model, (1, 2, 5, 6), **inputs)
    assert all(torch.equal(got[i], want[i]) for i in (1, 2, 5, 6))


def test_the_hooks_are_gone_after_a_forward_that_fails():
    model = _encoder(_qwen3)
    before = [len(layer._forward_hooks) for layer in model.layers]
    with pytest.raises(Exception):
        FC.select_hidden_states(model, (1, 2), input_ids=None, attention_mask=None)
    assert [len(layer._forward_hooks) for layer in model.layers] == before


def test_an_encoder_without_layers_gives_its_own_states():
    states = tuple(torch.full((1, 2), float(i)) for i in range(5))
    seen = []
    got = FC.select_hidden_states(lambda **kw: seen.append(kw) or SimpleNamespace(hidden_states=states), (1, 4), x=1)
    assert seen == [{"x": 1, "output_hidden_states": True}] and got[1] is states[1] and got[4] is states[4]


def _rows_seen(family, model, tok, prompts):
    """The forward's inputs as the family passes them (without how it asks for the states)."""
    seen = {}
    handle = model.register_forward_pre_hook(lambda m, a, kw: seen.update(kw), with_kwargs=True)
    try:
        new = family.encode_prompts(model, tok, prompts, 512)
    finally:
        handle.remove()
    return new, {k: v for k, v in seen.items() if k not in ("output_hidden_states", "use_cache")}


def _old_bundles(hidden):
    from rulztrainer.fibo.prompts import TEXT_ENCODER_OUT_LAYERS

    normalized = {}
    for layer in sorted({layer for layers in TEXT_ENCODER_OUT_LAYERS for layer in layers}):
        states = hidden[layer].float()
        normalized[layer] = (states * torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    return torch.stack([torch.cat([normalized[layer] for layer in layers], dim=-1)
                        for layers in TEXT_ENCODER_OUT_LAYERS], dim=1).cpu()


def _old_connector(conn, hidden):
    x = torch.cat([hidden[i].to(torch.float32) for i in conn.layers], dim=-1)
    x = (x - conn.input_mean.float()) / conn.input_std.float()
    x = torch.nn.functional.linear(x, conn.proj.weight.float()) * conn.output_std.float() + conn.output_mean.float()
    return torch.cat([conn.sink_embedding.float().expand(x.shape[0], 1, -1), x[:, 1:]], dim=1)


def _stacked(mod):
    return lambda model, h: torch.stack([h[i] for i in mod.SELECT_LAYERS], dim=2).to(torch.bfloat16).cpu()


def _cases():
    """family -> (module, encoder, the features [B, ...] as they were made from the full hidden_states, token axis,
    the states it reads)."""
    from rulztrainer.fibo import loading as fibo
    from rulztrainer.flux2 import loading as flux2
    from rulztrainer.flux3 import loading as flux3
    from rulztrainer.krea2 import loading as krea2
    from rulztrainer.ph3 import loading as ph3
    from rulztrainer.zimage import loading as zimage

    def ph3_encoder():
        g = torch.Generator().manual_seed(0)
        return ph3.attach_connector(_encoder(_qwen3vl_text, 36), ph3.build_connector({
            "input_mean": torch.randn(80, generator=g), "input_std": torch.rand(80, generator=g) + 0.5,
            "proj.weight": torch.randn(24, 80, generator=g) * 0.1, "output_mean": torch.randn(24, generator=g),
            "output_std": torch.rand(24, generator=g) + 0.5, "sink_embedding": torch.randn(24, generator=g)}))

    return {
        "krea2": (krea2, lambda: _encoder(_qwen3vl_text, 36), _stacked(krea2), krea2.SELECT_LAYERS),
        "flux2": (flux2, lambda: _encoder(_qwen3, 27, norm=False),
                  lambda m, h: _stacked(flux2)(m, h).flatten(2), flux2.SELECT_LAYERS),
        "flux3": (flux3, lambda: _encoder(_qwen3vl_text, 32, norm=False),
                  lambda m, h: _stacked(flux3)(m, h).flatten(2), flux3.SELECT_LAYERS),
        "zimage": (zimage, lambda: _encoder(_qwen3, 35, norm=False), lambda m, h: h[-1].to(torch.bfloat16).cpu(),
                   (35,)),
        "ph3": (ph3, ph3_encoder, lambda m, h: _old_connector(m.text_connector, h).to(torch.bfloat16).cpu(),
                ph3.HIDDEN_STATE_LAYERS),
        "fibo": (fibo, lambda: _encoder(_qwen3vl_text, 36), lambda m, h: _old_bundles(h),
                 (5, 7, 9, 11, 13, 16, 18, 20, 22, 24, 27, 29, 31, 33, 35)),
    }


FAMILIES = ("krea2", "flux2", "flux3", "zimage", "ph3", "fibo")
PROMPTS = ["a cat", "a photo of zxc woman standing on a beach at sunset", "", "red bicycle in the rain, close up"]


@torch.no_grad()
@pytest.mark.parametrize("name", FAMILIES)
def test_text_features_are_what_the_full_hidden_states_gave(name):
    from test_text_batching import _Tok

    family, make, old, _ = _cases()[name]
    model = make().to(torch.bfloat16)
    new, inputs = _rows_seen(family, model, _Tok(), PROMPTS)
    want = old(model, model(**inputs, output_hidden_states=True).hidden_states)
    for i, got in enumerate(new):
        row = want[i]
        if name == "fibo":  # [6, S, D]
            row = row[:, : got.shape[1]]
        elif name == "krea2":  # behind the template's prefix
            row = row[family.PREFIX_TOKENS:][: got.shape[0]]
        else:
            row = row[: got.shape[0]]
        assert got.dtype == torch.bfloat16 and got.is_contiguous() and torch.equal(got, row), (name, i)
        assert got.untyped_storage().nbytes() == got.numel() * 2  # its own memory, not the batch's


@torch.no_grad()
@pytest.mark.parametrize("name", FAMILIES)
def test_the_forward_holds_only_the_states_that_are_read(name):
    """At the final norm, every other layer's output is gone, and no key/value cache was filled."""
    from test_text_batching import _Tok

    family, make, _, wanted = _cases()[name]
    model = make()
    outputs, alive, caches = [], [], []
    handles = [layer.register_forward_hook(lambda m, a, out: outputs.append(weakref.ref(out.untyped_storage())))
               for layer in model.layers]
    handles += [layer.register_forward_pre_hook(lambda m, a, kw: caches.append(kw.get("past_key_values")),
                                                with_kwargs=True) for layer in model.layers]
    handles.append(model.norm.register_forward_hook(
        lambda m, a, out: alive.extend(i + 1 for i, ref in enumerate(outputs) if held(ref))))
    try:
        family.encode_prompts(model, _Tok(), PROMPTS, 512)
    finally:
        for handle in handles:
            handle.remove()
    assert set(alive) == set(wanted) | {len(model.layers)}  # (the last layer's is the norm's input)
    assert len(caches) == len(model.layers) and all(c is None for c in caches)


class CpuMoves(TorchFunctionMode):
    """The shapes of the tensors moved with .cpu()."""

    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.cpu:
            self.shapes.append(tuple(args[0].shape))
        return func(*args, **(kwargs or {}))


@torch.no_grad()
@pytest.mark.parametrize("name, moves", [("krea2", 12), ("fibo", 15)])
def test_the_layers_leave_the_gpu_one_by_one_before_they_are_stacked(name, moves):
    from test_text_batching import _Tok

    family, make, *_ = _cases()[name]
    model = make()
    with CpuMoves() as seen:
        family.encode_prompts(model, _Tok(), PROMPTS, 512)
    assert len(seen.shapes) == moves and all(len(s) == 3 and s[-1] == 16 for s in seen.shapes)


# ---------------------------------------------------------------- one-frame VAE passes


def _wan22_vae():
    from rulztrainer.pan2 import loading as PL

    config = json.loads((Path(PL.__file__).parent / "wan22_vae_config.json").read_text())
    accepted = set(inspect.signature(diffusers.AutoencoderKLWan.__init__).parameters)
    small = {**config, "base_dim": 8, "decoder_base_dim": 8, "num_res_blocks": 1}
    return diffusers.AutoencoderKLWan(**{k: v for k, v in small.items() if k in accepted}), PL


def _wan21_vae():
    from rulztrainer.pan2 import loading as PL

    g = torch.Generator().manual_seed(3)
    return diffusers.AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 2, 2], num_res_blocks=1,
                                      latents_mean=torch.randn(16, generator=g).tolist(),
                                      latents_std=(torch.rand(16, generator=g) + 0.5).tolist()), PL


def _qwen21_vae():
    from rulztrainer.qwen21 import loading as QL
    from rulztrainer.qwen21 import single_file as QSF

    if not hasattr(diffusers, "AutoencoderKLQwenImage21"):
        pytest.skip("this diffusers has no AutoencoderKLQwenImage21")
    config = {**QSF.vae_config(), "base_dim": 8, "decoder_base_dim": 8, "num_res_blocks": 1}
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    return diffusers.AutoencoderKLQwenImage21(**config), QL


VAES = {"wan22": _wan22_vae, "wan21": _wan21_vae, "qwen21": _qwen21_vae}


def _tiny_vae(name):
    torch.manual_seed(0)
    vae, family = VAES[name]()
    return vae.float().eval().requires_grad_(False), family


@pytest.mark.parametrize("name", list(VAES))
def test_a_still_goes_through_the_vae_without_its_causal_features(name, monkeypatch):
    """encode_images, decode_latents (plain and tiled) and decode_latents_grad: the numbers and gradients of the pass
    that kept the features, none of them kept; a clip still goes through with them."""
    vae, family = _tiny_vae(name)
    images = torch.rand(2, 3, 64, 96, generator=torch.Generator().manual_seed(1)) * 2 - 1

    def run():
        latents = family.encode_images(vae, images)
        seed = latents.clone().requires_grad_(True)
        picture = family.decode_latents_grad(vae, seed)
        grad, = torch.autograd.grad((picture * images).sum(), seed)
        out = [latents, family.decode_latents(vae, latents), picture.detach(), grad]
        with monkeypatch.context() as m:  # tiles smaller than the picture, through the same decode
            m.setattr(vae, "use_tiling", True)
            for side in ("height", "width"):
                m.setattr(vae, f"tile_sample_min_{side}", 32)
                m.setattr(vae, f"tile_sample_stride_{side}", 32)
            out.append(family._decode(vae, latents).detach())
        return out

    features = []

    def count(module, args, kwargs, out):  # (after the family's hook changed kwargs: what the pass really got)
        features.append(kwargs.get("feat_cache") is not None)

    handles = [part.register_forward_hook(count, with_kwargs=True) for part in (vae.encoder, vae.decoder)]
    new = run()
    assert len(features) > 5 and not any(features)  # (one encode, three whole decodes and the tiles)
    features.clear()
    with monkeypatch.context() as m:  # as it was: the VAE's own pass
        m.setattr(family, "still_vae_cache_disabled", lambda *a: contextlib.nullcontext())
        old = run()
    assert features and all(features)
    assert all(torch.equal(a, b) for a, b in zip(new, old)) and float(new[3].abs().max()) > 0
    features.clear()
    if name != "qwen21":
        clip = torch.rand(1, 3, 5, 32, 32) * 2 - 1
        assert family.decode_video(vae, family.encode_video(vae, clip)).shape == (5, 3, 32, 32)
        assert features and all(features)
    for handle in handles:
        handle.remove()


def test_the_still_pass_takes_less_memory_and_a_stand_in_vae_is_left_alone():
    vae, family = _tiny_vae("wan22")
    latents = torch.randn(1, 48, 8, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad(), Live() as old:
        vae.decode(latents.unsqueeze(2))
    with torch.no_grad(), Live() as new:
        family.decode_latents(vae, latents)
    assert new.peak < 0.85 * old.peak
    stub = SimpleNamespace(encoder=None, decoder=None)
    with FC.still_vae_cache_disabled(stub, "encoder"), FC.still_vae_cache_disabled(stub, "decoder"):
        pass


# ---------------------------------------------------------------- a clip's pixels


def _frames(n, w, h):
    from PIL import Image

    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for _ in range(n)]


def _old_pixels(arr, *axes):
    return torch.from_numpy(arr).permute(*axes).float() / 127.5 - 1.0


def test_every_8_bit_value_converts_as_before():
    values = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(D.unit_pixels(values), values.float() / 127.5 - 1.0)


def test_a_clip_is_converted_in_one_float_copy(monkeypatch, tmp_path):
    from rulztrainer import clips

    frames = _frames(9, 64, 48)
    monkeypatch.setattr(clips, "read_frames", lambda *a, transform=None, **k: [transform(f) for f in frames])
    with Live() as live:
        got = D.load_clip_fit(tmp_path / "a.mp4", 9, 64, 48, TrainConfig(), 24.0)
    want = _old_pixels(np.stack([np.asarray(f) for f in frames]), 3, 0, 1, 2)
    assert torch.equal(got, want) and got.stride() == want.stride() and got.dtype == torch.float32
    assert live.peak <= got.numel() * 5  # the 8-bit frames and one float copy
    raw = D.load_clip_fit(tmp_path / "a.mp4", 9, 64, 48, TrainConfig(), 24.0, raw=True)
    assert raw.dtype == torch.uint8 and torch.equal(D.unit_pixels(raw), want)


def test_clips_wait_in_the_queue_as_8_bit_and_encode_as_before(monkeypatch, tmp_path):
    from rulztrainer import clips
    from safetensors.torch import load_file

    frames, still = _frames(9, 64, 64), _frames(1, 64, 64)[0]
    still.save(tmp_path / "s.png")
    monkeypatch.setattr(clips, "read_frames", lambda *a, transform=None, **k: [transform(f) for f in frames])
    queued, encoded = [], []

    class Prefetch(D.LatentPrefetch):
        def get(self, i):
            queued.append(super().get(i))
            return queued[-1]

    def encode(vae, x):
        encoded.append(x.clone())
        return x.flatten(1, -3).mean(1, keepdim=True).expand(-1, 4, -1, -1).contiguous()

    arch = SimpleNamespace(encode_video=encode, encode_images=encode, video_fps=24.0, i2v=False)
    monkeypatch.setattr(D, "LatentPrefetch", Prefetch)
    monkeypatch.setattr(D, "get_arch", lambda cfg: arch)
    items = [D.Item(image=tmp_path / name, caption="", width=64, height=64, latent_path=tmp_path / f"{name}.lat",
                    latent_flip_path=tmp_path / f"{name}.flip", text_path=tmp_path / "t", frames=n)
             for name, n in (("c.mp4", 9), ("s.png", 1))]
    D.cache_latents(items, TrainConfig(), SimpleNamespace(device="cpu"))
    assert [t.dtype for t in queued] == [torch.uint8, torch.float32]
    clip = _old_pixels(np.stack([np.asarray(f) for f in frames]), 3, 0, 1, 2)
    picture = _old_pixels(np.asarray(still).copy(), 2, 0, 1)
    want = [clip, clip.flip(-1), picture, picture.flip(-1)]
    assert len(encoded) == 4 and all(torch.equal(e[0], w) for e, w in zip(encoded, want))
    assert torch.equal(load_file(str(items[0].latent_path))["latent"], encode(None, clip.unsqueeze(0))[0])


# ---------------------------------------------------------------- a decoded clip


def _decoded(family, dtype):
    """(latents, a stand-in VAE that decodes to `frames`, frames) for the family's decode_video."""
    frames = torch.randn(1, 3, 9, 64, 64, generator=torch.Generator().manual_seed(5)).mul(1.5).to(dtype)
    made = []

    def decode(z, *a, return_dict=False):
        made.append(frames.clone())
        return (made.pop(),)

    channels = {"h3": 24, "pan2": 48, "ltx2": 16}[family]
    part = torch.nn.Linear(1, 1).to(dtype)
    stats = dict(latents_mean=[0.0] * channels, latents_std=[1.0] * channels)
    vae = SimpleNamespace(device=torch.device("cpu"), decode=decode, post_quant_conv=part, parameters=part.parameters,
                          config=SimpleNamespace(latent_channels=channels, z_dim=channels, **stats))
    return torch.zeros(1, channels, 2, 2, 2), vae, frames


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])  # (fp32: .float() is no copy)
@pytest.mark.parametrize("family", ["h3", "pan2", "ltx2"])
def test_a_decoded_clip_is_finished_in_place(family, dtype, monkeypatch):
    from rulztrainer.h3 import loading as HL
    from rulztrainer.ltx2 import loading as LL
    from rulztrainer.pan2 import loading as PL

    latents, vae, frames = _decoded(family, dtype)
    monkeypatch.setattr(LL, "_video_module", lambda v: v)
    monkeypatch.setattr(LL, "_denormalize", lambda v, z: z)
    x = frames[0].transpose(0, 1).float()
    if family == "h3":
        pm, ps = HL._pixel_norm(x)
        want = ((x * ps + pm) * 2.0 - 1.0).clamp(-1, 1)
    else:
        want = x.clamp(-1, 1)
    with Live() as live:
        got = {"h3": HL, "pan2": PL, "ltx2": LL}[family].decode_video(vae, latents)
    assert torch.equal(got, want) and got.dtype == torch.float32 and got.stride() == want.stride()
    decoded = frames.numel() * frames.element_size()
    clip = 0 if dtype == torch.float32 else frames.numel() * 4
    assert live.peak < 1.1 * (decoded + clip)  # the VAE's own output and at most one fp32 copy of it


# ---------------------------------------------------------------- H3's rows before the concatenation


@pytest.mark.parametrize("clip", [False, True])
def test_h3_rows_are_gone_once_they_are_in_the_sequence(clip):
    from test_h3 import TINY

    from rulztrainer.h3.model import MiniMaxH3Transformer

    torch.manual_seed(0)
    model = MiniMaxH3Transformer(**TINY).float().eval().requires_grad_(False)
    latents = torch.randn(1, 24, *((7,) if clip else ()), 4, 6)
    refs, alive = {}, []
    names = ("video_patch_proj", "audio_patch_proj", "token_refiner")

    def note(name):
        def hook(module, args, out):
            refs[name] = weakref.ref(out.untyped_storage())
            if name == "video_patch_proj":
                refs["rows"] = weakref.ref(args[0].untyped_storage())
        return hook

    handles = [getattr(model, name).register_forward_hook(note(name)) for name in names]
    handles += [block.register_forward_pre_hook(lambda m, a: alive.append([n for n, r in refs.items() if held(r)]))
                for block in model.blocks]
    with torch.no_grad():
        model(latents, torch.tensor([500.0]), torch.randn(1, 5, TINY["text_dim"]))
    for handle in handles:
        handle.remove()
    assert set(refs) == {*names, "rows"} and alive == [[]] * len(model.blocks)


def test_an_i2v_picture_is_encoded_without_the_causal_features_and_a_clip_with_them(monkeypatch):
    from rulztrainer.wan22 import i2v

    vae, _ = _tiny_vae("wan21")
    first = torch.rand(1, 3, 32, 48, generator=torch.Generator().manual_seed(2)) * 2 - 1
    kept = []
    handle = vae.encoder.register_forward_hook(
        lambda m, args, kwargs, out: kept.append(kwargs.get("feat_cache") is not None), with_kwargs=True)
    still = i2v.condition_latent(vae, first, 1, 32, 48)
    assert kept and not any(kept)
    kept.clear()
    clip = i2v.condition_latent(vae, first, 5, 32, 48)
    assert kept and all(kept) and clip.shape[2] == 2
    monkeypatch.setattr(i2v, "still_vae_cache_disabled", lambda *a: contextlib.nullcontext())
    assert torch.equal(still, i2v.condition_latent(vae, first, 1, 32, 48))  # as it was
    handle.remove()
