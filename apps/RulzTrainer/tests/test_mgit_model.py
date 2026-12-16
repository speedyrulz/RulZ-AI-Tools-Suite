"""Ostris MGIT's transformer, losses and feature loss (rulztrainer/mgit/model.py, losses.py) against ostris' own code:
tests/fixtures/mgit/mgit_golden.pt holds what the model card's file and ai-toolkit's get_llm_loss gave for the tiny
checkpoint of tests/fixtures/mgit/tiny.py (make_mgit_golden.py writes it). fp32 on the CPU."""
import sys
from pathlib import Path

import pytest
import torch

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mgit"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(FIXTURES)]
import tiny  # noqa: E402

from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.mgit import codes as C  # noqa: E402
from rulztrainer.mgit import loading as LD  # noqa: E402
from rulztrainer.mgit import losses as L  # noqa: E402
from rulztrainer.mgit import model as M  # noqa: E402
from rulztrainer.mgit import tokenizer as T  # noqa: E402

GRAD_NAMES = ("layers.0.self_attn.q_proj.weight", "layers.1.self_attn.v_proj.weight", "layers.0.mlp.down_proj.weight")


def close(got, want, rel=2e-4):
    """Equal up to rounding: within `rel` of the wanted tensor's largest value (another torch build or CPU sums in
    another order)."""
    assert got.shape == want.shape
    diff = (got.float() - want.float()).abs().max().item()
    assert diff <= rel * max(want.abs().max().item(), 1e-12), diff


@pytest.fixture(scope="module")
def golden():
    return torch.load(FIXTURES / "mgit_golden.pt", weights_only=True)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny.write(tmp_path_factory.mktemp("mgit") / "tiny.safetensors")


@pytest.fixture
def model(checkpoint):
    return LD.load_transformer_file(checkpoint, "cpu", "none", dtype=torch.float32)


@pytest.fixture(scope="module")
def data(golden):
    """The batch in the trainer's layout: codes, the model input with golden's hidden codes, the prompts' rows."""
    raw = tiny.inputs()
    codes = T.to_house(golden["codes"])
    h, w = tiny.GRID
    sigma = torch.tensor(tiny.SHARES)
    order = C.draw_order(codes.shape, torch.Generator().manual_seed(42))
    table = tiny.state()[LD.EMBED_KEY]
    return {"codes": codes, "input": C.corrupt(codes, order, sigma), "embeds": table[raw["ids"]], "mask": raw["valid"],
            "images": raw["images"], "sigma": sigma, "order": order, "hw": (h, w)}


def in_ostris_order(x):
    """[B, G, h, w, ...] -> (B, n, ...), the order the goldens are in."""
    return x.movedim(1, 3).flatten(1, 3)


def run(model, data, **kw):
    return model(data["input"], data["sigma"] * 1000, data["embeds"], data["mask"], **kw)


# ---------------------------------------------------------------- the forward


def test_input_hides_the_codes_ai_toolkit_hides(golden, data):
    assert torch.equal(in_ostris_order(C.hidden_mask(data["input"])), golden["masked"])


def test_joint_forward_matches_ostris(model, golden, data):
    with torch.no_grad():
        states = run(model, data)
    assert states.shape == (2, tiny.GROUPS, *tiny.GRID, tiny.STATE)
    close(in_ostris_order(states), golden["states"])


def test_cached_text_forward_matches_ostris_and_the_joint_one(model, golden, data):
    with torch.no_grad():
        states = model.forward_image(data["input"], model.encode_text(data["embeds"], data["mask"]))
        close(in_ostris_order(states), golden["states_cached"])
        close(states, run(model, data))


def test_rows_of_different_text_length_equal_the_rows_alone(model, data):
    with torch.no_grad():
        both = run(model, data)
        for i, n in enumerate(tiny.TEXT_LENS):
            alone = model(data["input"][i: i + 1], None, data["embeds"][i: i + 1, :n], data["mask"][i: i + 1, :n])
            close(both[i: i + 1], alone)
            assert (both[1 - i] - alone[0]).abs().max() > 1e-2  # (the rows do differ)


def test_the_padding_after_a_prompt_does_not_matter(model, data):
    embeds = data["embeds"].clone()
    embeds[1, tiny.TEXT_LENS[1]:] = 37.0
    with torch.no_grad():
        close(model(data["input"], None, embeds, data["mask"]), run(model, data))


def test_structure_is_read_from_the_file(model):
    assert (model.code_levels, model.code_groups, model.codebook_size, model.code_side) == (
        tiny.LEVELS, tiny.GROUPS, tiny.CODEBOOK, tiny.SIDE)
    assert len(model.layers) == tiny.DEPTH and model.text_dim == tiny.DIM
    assert not hasattr(model, "embed_tokens")
    assert model.split_tail_modules() == [model.norm, model.code_proj, model.code_head]


def test_skipped_layers_do_not_run(model, data):
    with torch.no_grad():
        skipped = run(model, data, skip_layers=[1])
        del model.layers[1]
        close(skipped, run(model, data))


def test_bf16_runs_in_the_weights_precision(checkpoint, golden, data):
    model = LD.load_transformer_file(checkpoint, "cpu", "none")
    # (without oneDNN: its bf16 matmuls die on some CPUs)
    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
        states = run(model, data)
        assert states.dtype == torch.bfloat16 and model.code_logits(states).dtype == torch.float32
    assert model.dtype == torch.bfloat16
    close(in_ostris_order(states), golden["states"], rel=0.05)


@pytest.mark.parametrize("bad, message", [
    (lambda x: x.to(torch.bfloat16), "float32"), (lambda x: x.half(), "float32"), (lambda x: x + 0.25, "whole"),
    (lambda x: x.clamp_min(-1) + tiny.CODEBOOK, "whole"), (lambda x: x - 1, "whole"),
    (lambda x: x * float("nan"), "whole"),
    (lambda x: x[:, :2], "codes"), (lambda x: x[..., :5], "multiple"), (lambda x: x[..., :3, :], "multiple")])
def test_a_model_input_that_is_not_codes_is_refused(model, data, bad, message):
    with pytest.raises(ValueError, match=message):
        model(bad(data["input"]), None, data["embeds"], data["mask"])


def test_int64_codes_are_taken(model, data):
    with torch.no_grad():
        close(model(data["input"].long(), None, data["embeds"], data["mask"]), run(model, data))


def test_another_familys_options_are_refused(model, data):
    with pytest.raises(TypeError, match="ref_latents"):
        run(model, data, ref_latents=torch.zeros(1))
    with pytest.raises(ValueError, match="encoder_hidden_states"):
        model(data["input"], None, data["embeds"][..., :8], data["mask"])


def test_code_layers_that_do_not_fit_are_refused(model):
    for change in ({"code_groups": 2}, {"code_levels": (4, 3, 4)}, {"state_dim": 8}, {"head_dim": 64}):
        with pytest.raises(ValueError), torch.device("meta"):
            M.MGITTransformer(**{**model.config, **change})


# ---------------------------------------------------------------- the loss


def loss_parts(model, data, digits=False):
    states = run(model, data)
    return L.code_loss_map(model, states, data["input"], data["codes"], digits=digits)


def grads(model, loss):
    params = dict(model.named_parameters())
    loss.backward()
    return {n: params[n].grad for n in GRAD_NAMES}


def test_loss_and_gradients_match_ai_toolkits_get_llm_loss(model, golden, data):
    """h != w, from the [B, G, h, w] codes through corrupt, the model and the loss map: an axis slip changes it (the
    next test)."""
    for n in GRAD_NAMES:
        model.get_parameter(n).requires_grad_(True)
    loss, digits = loss_parts(model, data)
    assert digits is None and loss.shape == data["codes"].shape
    assert (loss[~C.hidden_mask(data["input"])] == 0).all()
    close(loss.mean().detach(), golden["loss_ce"], rel=1e-5)
    close(loss.mean().detach(), torch.tensor(golden["logs_ce"]["loss/ce"]), rel=1e-5)
    got = grads(model, loss.mean())
    for n in GRAD_NAMES:
        close(got[n][::4, ::4], golden["grads_ce"][n])


def slip_from_house(codes):
    """from_house with rows and columns swapped in memory (the shape stays right)."""
    b, g, h, w = codes.shape
    return codes.permute(0, 3, 2, 1).reshape(b, h, w, g).long()


def test_an_axis_slip_fails_the_comparison(model, golden, data, monkeypatch):
    with torch.no_grad():
        monkeypatch.setattr(M, "from_house", slip_from_house)  # into the model
        assert abs(loss_parts(model, data)[0].mean() - golden["loss_ce"]) > 1e-3
        monkeypatch.undo()
        b, g, h, w = data["codes"].shape
        # the states out of the model read with rows and columns swapped
        states = run(model, data).transpose(2, 3).reshape(b, g, h, w, -1)
        slipped = L.code_loss_map(model, states, data["input"], data["codes"])[0].mean()
        assert abs(slipped - golden["loss_ce"]) > 1e-3
        # the mask drawn along [G, h, w] instead of (h, w, G)
        order = C.halton_rank(h, w, g, b, torch.Generator().manual_seed(42)).argsort(1).argsort(1).view(b, g, h, w)
        wrong = {**data, "input": C.corrupt(data["codes"], order.float(), data["sigma"])}
        assert abs(loss_parts(model, wrong)[0].mean() - golden["loss_ce"]) > 1e-3


def test_the_map_is_each_rows_mean_over_its_hidden_codes(model, data):
    with torch.no_grad():
        loss = loss_parts(model, data)[0]
        logits = model.code_logits(run(model, data))
    hidden = C.hidden_mask(data["input"])
    for i in range(2):
        ce = torch.nn.functional.cross_entropy(logits[i][hidden[i]], data["codes"][i][hidden[i]].long())
        close(loss[i].mean(), ce, rel=1e-5)


def test_the_chunk_size_does_not_change_the_loss(model, data, monkeypatch):
    with torch.no_grad():
        whole, whole_digits = loss_parts(model, data, digits=True)
        monkeypatch.setattr(L, "LOGITS_CHUNK", 7)
        close(loss_parts(model, data, digits=True)[0], whole)
        close(loss_parts(model, data, digits=True)[1], whole_digits)


def test_the_loss_refuses_codes_that_were_rounded(model, data):
    with torch.no_grad():
        states = run(model, data)
        with pytest.raises(ValueError, match="float32"):
            L.code_loss_map(model, states, data["input"], data["codes"].to(torch.bfloat16))
        with pytest.raises(ValueError, match="same pictures"):
            L.code_loss_map(model, states[:1], data["input"], data["codes"])


def test_gradients_reach_every_linear_a_lora_can_sit_on_and_checkpointing_keeps_them(checkpoint, data, monkeypatch):
    calls = []
    real = M.checkpointed
    monkeypatch.setattr(M, "checkpointed", lambda *a: calls.append(1) or real(*a))
    found = []
    for on in (False, True):
        model = LD.load_transformer_file(checkpoint, "cpu", "none", dtype=torch.float32).train()
        model.gradient_checkpointing = on
        params = {n: p for n, p in model.named_parameters() if LD.QUANT_FILTER(n.removesuffix(".weight"))}
        assert len(params) == 7 * tiny.DEPTH
        for p in params.values():
            p.requires_grad_(True)
        loss_parts(model, data)[0].mean().backward()
        assert len(calls) == (tiny.DEPTH if on else 0)
        found.append({n: p.grad for n, p in params.items()})
        # the last block's keys and values of the text rows are read by nothing, but its image rows' are
        assert all(p.grad is not None and p.grad.abs().max() > 0 for p in params.values())
    for n, g in found[0].items():
        close(found[1][n], g, rel=1e-6)


def test_kept_blocks_are_not_checkpointed(model, data, monkeypatch):
    calls = []
    real = M.checkpointed
    monkeypatch.setattr(M, "checkpointed", lambda *a: calls.append(1) or real(*a))
    model.train().gradient_checkpointing = True
    model.layers[0].keep_activations = True
    run(model, data)
    assert len(calls) == tiny.DEPTH - 1
    calls.clear()
    with torch.no_grad():
        run(model, data)
    assert not calls


# ---------------------------------------------------------------- the decoded-picture loss


@pytest.fixture(scope="module")
def feature_loss():
    """In fp64 with the tokenizer (exact_vae), as the goldens are: the tiny random decoder magnifies fp32's rounding, which
    the number of CPU threads changes (other test files set it)."""
    return L.FeatureLoss("cpu", torch.float64, encoder=tiny.siglip())


def exact_vae(checkpoint):
    return LD.load_tokenizer_file(checkpoint, "cpu").double()


def test_picture_features_match_ai_toolkits(feature_loss, golden, data):
    with torch.no_grad():
        close(feature_loss.features(data["images"]), golden["features"])


def feature_parts(model, vae, feature_loss, golden, data):
    states = run(model, data)
    loss, digits = L.code_loss_map(model, states, data["input"], data["codes"], digits=True)
    return loss.mean(), L.feature_term(vae, feature_loss, data["input"], data["codes"], digits, golden["features"],
                                       tiny.CUTOFF)


def test_feature_term_and_its_gradients_match_ai_toolkits(model, checkpoint, feature_loss, golden, data):
    """Only the first picture has enough known codes (tiny.SHARES, CUTOFF): the term is its MSE times one half."""
    vae = exact_vae(checkpoint)
    for n in GRAD_NAMES:
        model.get_parameter(n).requires_grad_(True)
    assert L.feature_rows(data["input"], tiny.CUTOFF).tolist() == [True, False]
    ce, term = feature_parts(model, vae, feature_loss, golden, data)
    assert term.share == 0.5 and not term.mse.requires_grad
    close(term.mse, torch.tensor(golden["logs"]["loss/code_siglip_mse"]))
    close((ce + term.term).detach(), golden["loss"])
    got = grads(model, ce + term.term)
    for n in GRAD_NAMES:
        close(got[n][::4, ::4], golden["grads"][n], rel=2e-3)
        # (it is not the cross-entropy's gradient alone)
        assert (golden["grads"][n] - golden["grads_ce"][n]).abs().max() > 0.1 * golden["grads_ce"][n].abs().max()


def test_feature_term_one_picture_at_a_time_is_the_same(model, checkpoint, feature_loss, golden, data):
    """How the trainer calls it: the pictures' terms, each alone, averaged over the batch."""
    vae = exact_vae(checkpoint)
    with torch.no_grad():
        _, term = feature_parts(model, vae, feature_loss, golden, data)
        digits = L.code_loss_map(model, run(model, data), data["input"], data["codes"], digits=True)[1]
        first = digits[: int(C.hidden_mask(data["input"][0]).sum())]
        one = L.feature_term(vae, feature_loss, data["input"][:1], data["codes"][:1], first, golden["features"][:1],
                             tiny.CUTOFF)
        close(one.term / 2, term.term)
        assert L.feature_term(vae, feature_loss, data["input"][1:], data["codes"][1:], digits[len(first):],
                              golden["features"][1:], tiny.CUTOFF) is None


def test_features_of_another_size_are_refused(feature_loss, golden, data):
    with pytest.raises(ValueError, match="another size"):
        feature_loss(data["images"][..., :64], golden["features"])


def test_the_resize_stays_within_the_patch_limit():
    for h, w in ((1024, 1024), (832, 1216), (512, 512), (2048, 512), (64, 96)):
        th, tw = L._target_hw(h, w, 16, L.MAX_PATCHES)
        assert th % 16 == tw % 16 == 0 and (th // 16) * (tw // 16) <= L.MAX_PATCHES
    assert L._target_hw(1024, 1024, 16, 1024) == (512, 512) and L._target_hw(64, 96, 16, 1024) == (64, 96)


# ---------------------------------------------------------------- quantized blocks


@pytest.mark.parametrize("fmt", ["int8_convrot", "nvfp4"])
def test_quantized_blocks_run_and_pass_a_gradient(checkpoint, data, fmt):
    plain = LD.load_transformer_file(checkpoint, "cpu", "none", dtype=torch.float32)
    model = LD.load_transformer_file(checkpoint, "cpu", fmt, dtype=torch.float32, min_dim=64)
    quantized = [n for n, m in model.named_modules() if isinstance(m, Q.QuantLinear)]
    assert len(quantized) == 7 * tiny.DEPTH and all(LD.QUANT_FILTER(n) for n in quantized)
    assert type(model.code_head) is type(model.code_in) is type(model.code_proj) is torch.nn.Linear
    embeds = data["embeds"].clone().requires_grad_(True)
    states = model(data["input"], None, embeds, data["mask"])
    with torch.no_grad():
        want = run(plain, data)
    assert ((states - want).norm() / want.norm()).item() < (0.1 if fmt == "int8_convrot" else 0.5)
    L.code_loss_map(model, states, data["input"], data["codes"])[0].mean().backward()
    assert embeds.grad.abs().max() > 0


def test_the_real_sizes_are_large_enough_to_quantize():
    for shape in ((4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)):  # q / o, k / v, gate / up, down
        assert Q.can_quantize(torch.empty(shape, device="meta"), "int8_convrot")
