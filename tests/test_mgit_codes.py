"""Ostris MGIT's picture codes: the image tokenizer (rulztrainer/mgit/tokenizer.py) and which codes are hidden
(codes.py) against ostris' own code (tests/fixtures/mgit/mgit_golden.pt, see make_mgit_golden.py)."""
import sys
from pathlib import Path

import pytest
import torch

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mgit"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(FIXTURES)]
import tiny  # noqa: E402

from rulztrainer.mgit import codes as C  # noqa: E402
from rulztrainer.mgit import loading as LD  # noqa: E402
from rulztrainer.mgit import tokenizer as T  # noqa: E402


@pytest.fixture(scope="module")
def golden():
    return torch.load(FIXTURES / "mgit_golden.pt", weights_only=True)


@pytest.fixture(scope="module")
def vae(tmp_path_factory):
    return LD.load_tokenizer_file(tiny.write(tmp_path_factory.mktemp("mgit") / "tiny.safetensors"), "cpu")


@pytest.fixture(scope="module")
def exact_vae(tmp_path_factory):
    """In fp64, as the golden pictures are: the tiny random decoder magnifies fp32's rounding, which the number of CPU
    threads changes (other test files set it)."""
    return LD.load_tokenizer_file(tiny.write(tmp_path_factory.mktemp("mgit") / "tiny.safetensors"), "cpu").double()


def gen(seed=42):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- the tokenizer


def test_pictures_become_ostris_codes(vae, golden):
    images = tiny.inputs()["images"]
    assert torch.equal(vae.encode(images), golden["codes"])
    assert golden["codes"].unique().numel() > 20  # (not one code everywhere)
    codes = LD.encode_images(vae, images)
    assert codes.dtype == torch.float32 and codes.shape == (2, tiny.GROUPS, *tiny.GRID)
    for y, x, slot in ((0, 5, 2), (3, 0, 1), (2, 4, 0)):
        assert codes[1, slot, y, x] == golden["codes"][1, y, x, slot]


def test_codes_become_ostris_pictures(vae, exact_vae, golden):
    exact = exact_vae.decode(golden["codes"])
    assert exact.dtype == golden["decoded"].dtype == torch.float64
    assert (exact[:, :, ::3, ::3] - golden["decoded"]).abs().max() < 1e-9
    images = LD.decode_latents(vae, T.to_house(golden["codes"]))  # the trainer's way there, in fp32
    assert images.shape == (2, 3, 64, 96) and images.dtype == torch.float32
    assert (images - exact).abs().max() < 1e-2


def test_the_decode_with_a_gradient_is_the_same_picture(vae, golden):
    codes = golden["codes"]
    plain = vae.decode(codes)
    weights = vae.digit_weights(codes)
    assert weights.sum().item() == codes.numel() * len(tiny.LEVELS)
    grads = []
    for on in (False, True):
        vae.gradient_checkpointing = on
        w = weights.clone().requires_grad_(True)
        image = vae.decode_weights(w, *tiny.GRID)
        assert (image - plain).abs().max() < 1e-4
        image.square().sum().backward()
        grads.append(w.grad)
    assert grads[0].abs().max() > 0 and torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-5)


def test_layout_round_trip():
    codes = torch.arange(2 * 4 * 6 * 3).view(2, 4, 6, 3)
    house = T.to_house(codes)
    assert house.shape == (2, 3, 4, 6) and house.dtype == torch.float32
    assert torch.equal(T.from_house(house), codes)
    house[0, 1, 2, 3] = C.HIDDEN
    assert T.from_house(house)[0, 2, 3, 1] == -1


def test_digits_and_indices_are_each_others_inverse():
    q = T.FSQuantizer((8, 8, 8, 5, 5, 5), 8)  # the released tokenizer's
    assert q._basis[:6].tolist() == [1, 8, 64, 512, 2560, 12800] and q._levels.numel() == 48
    codes = torch.randint(0, 64000, (3, 7, 8), generator=gen())
    assert torch.equal(q.to_indices(q.to_digits(codes)), codes)
    assert q.digits(torch.full((1, 48), 50.0)).tolist() == [[7, 7, 7, 4, 4, 4] * 8]
    assert q.digits(torch.full((1, 48), -50.0)).tolist() == [[0] * 48]


def test_a_tokenizer_with_windowed_attention_is_refused(vae):
    state = {**vae.state_dict(), "attn_window": torch.tensor(8)}
    with pytest.raises(ValueError, match="windowed"):
        T.build(state)
    with pytest.raises(ValueError, match="no image tokenizer"):
        T.build({})


def test_a_hidden_code_cannot_be_decoded(vae, golden):
    codes = T.to_house(golden["codes"])
    codes[0, 0, 0, 0] = C.HIDDEN
    with pytest.raises(ValueError, match="to decode"):
        LD.decode_latents(vae, codes)


# ---------------------------------------------------------------- the order and the mask


def test_the_order_is_ostris_halton_order(golden):
    order = C.draw_order((2, tiny.GROUPS, *tiny.GRID), gen())
    assert order.dtype == torch.float32 and order.shape == (2, tiny.GROUPS, *tiny.GRID)
    assert torch.equal(order.movedim(1, 3).flatten(1).long(), golden["place"])


def test_the_hidden_codes_are_ai_toolkits_halton_mask(golden):
    shape = (2, tiny.GROUPS, *tiny.GRID)
    codes = T.to_house(golden["codes"])
    for share in (torch.tensor(tiny.SHARES), torch.tensor(tiny.SHARES).view(2, 1, 1, 1)):
        given = C.corrupt(codes, C.draw_order(shape, gen()), share)
        hidden = C.hidden_mask(given)
        assert torch.equal(hidden.movedim(1, 3).flatten(1), golden["masked"])
        assert torch.equal(given[~hidden], codes[~hidden]) and (given[hidden] == C.HIDDEN).all()
        assert given.dtype == torch.float32


def test_the_order_is_a_permutation_per_picture_and_the_seed_decides_it():
    shape = (3, 8, 64, 64)  # a 1024 px picture
    order = C.draw_order(shape, gen(1))
    n = 8 * 64 * 64
    assert torch.equal(order.flatten(1).sort(1).values, torch.arange(n).float().expand(3, n))
    assert torch.equal(order, C.draw_order(shape, gen(1)))
    assert not torch.equal(order, C.draw_order(shape, gen(2))) and not torch.equal(order[0], order[1])
    # evenly spread over the picture: with a quarter of the codes known, the count in each 64 px square varies far less
    # than a random order's does
    def spread(place):
        return (place < n // 4).view(3, 8, 16, 4, 16, 4).sum((1, 3, 5)).float().std()

    assert spread(order) < 0.5 * spread(torch.rand(3, n, generator=gen()).argsort(1).argsort(1))


def test_at_least_one_code_is_hidden_and_share_one_hides_all():
    codes = torch.zeros(3, 3, 4, 6)
    order = C.draw_order(codes.shape, gen())
    hidden = C.hidden_mask(C.corrupt(codes, order, torch.tensor([0.0, 0.5, 1.0]))).flatten(1).sum(1)
    assert hidden.tolist() == [1, 36, 72]
    assert C.hidden_mask(C.corrupt(codes, order, 1.0)).all()
    with pytest.raises(ValueError, match="not for codes"):
        C.corrupt(codes, order[:, :2], 0.5)


def test_check_codes():
    ok = torch.tensor([0.0, 5.0, 63999.0])
    C.check_codes(ok, 64000)
    C.check_codes(ok.long(), 64000)
    C.check_codes(torch.tensor([-1.0]), 64000, C.HIDDEN)
    for bad in (ok.to(torch.bfloat16), ok.double(), ok + 1, ok + 0.5, ok - 1, ok / 0):
        with pytest.raises(ValueError):
            C.check_codes(bad, 64000)


def test_straight_through_digits_match_ai_toolkits(golden):
    logits = torch.randn(5, tiny.CODEBOOK, generator=gen(3)).requires_grad_(True)
    pull = torch.randn(5, sum(tiny.LEVELS), generator=gen(4))
    digits = C.straight_through_digits(logits, tiny.LEVELS)
    assert torch.allclose(digits, golden["digits"], atol=1e-6)
    (digits * pull).sum().backward()
    assert torch.allclose(logits.grad, golden["digits_grad"], atol=1e-6)
    # in value: one 1 per digit, at the best code's
    assert torch.allclose(digits.detach().sum(1), torch.full((5,), float(len(tiny.LEVELS))), atol=1e-5)
