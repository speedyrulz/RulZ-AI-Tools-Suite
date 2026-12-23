"""Ostris MGIT's readings (mgit/readings.py) on the tiny checkpoint, CPU: the region sweeps' number (exp of the mean
cross-entropy over the region's hidden codes / codebook size) and the training maps' loss, effect and attention, each
against a slow loop written here from the model's own logits (not code_loss_map, not the reader's helpers), and the
traps: a known code must not count, an empty region reads 0, bf16 must not touch a code, batching must not move a
number.

The real loop (maps, sweeps, held-out photos, resume, races) is tests/test_mgit_loop_readings.py."""
# ruff: noqa: F811  (the fixtures are imported from test_mgit_step.py)
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer import trainmaps as TM  # noqa: E402
from rulztrainer.mgit import codes as C  # noqa: E402
from rulztrainer.mgit import loading as M  # noqa: E402
from rulztrainer.mgit.readings import CodeReader, region_perplexities  # noqa: E402
from rulztrainer.regionwatch import CHANNELS, COLUMNS  # noqa: E402
from test_mgit_step import MGIT, checkpoint, one_thread, tiny  # noqa: E402,F401  (fixtures)
from test_trainmaps import FakeItem  # noqa: E402

READER = CodeReader()
K = tiny.CODEBOOK
G = tiny.GROUPS
H, W = tiny.GRID


@pytest.fixture(scope="module")
def model(checkpoint):
    return M.load_transformer_file(str(checkpoint), "cpu", "none", dtype=torch.float32).eval()


def codes_of(n=2, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, K, (n, G, H, W), generator=g).float()


def text_of(n=2, length=5, seed=4):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, length, tiny.DIM, generator=g), torch.ones(n, length, dtype=torch.bool)


def soft_parts(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (7, H, W), generator=g, dtype=torch.uint8)


def weights(parts):
    """{column: [h, w] weight} the way the sweep's regions are defined (the parser's classes, soft)."""
    f = parts[:6].float() / 255.0
    return {c: sum(f[ch] for ch in CHANNELS[c]) for c in COLUMNS}


def guess(model, states, b, g, y, x):
    """The model's log-probabilities of one code, made from its own logits."""
    return F.log_softmax(model.code_logits(states[b, g, y, x][None]).double(), dim=-1)[0]


def slow_region_readings(model, states, given, codes, b, parts):
    """([reading per column], [cells]): exp(weighted mean cross-entropy over the hidden codes) / codebook."""
    w = weights(parts)
    ce = {}
    n = {}
    for y in range(H):
        for x in range(W):
            hidden = [g for g in range(G) if given[b, g, y, x] < 0]
            n[y, x] = len(hidden)
            ce[y, x] = sum(-float(guess(model, states, b, g, y, x)[int(codes[b, g, y, x])]) for g in hidden)
    out, cells = [], []
    for c in COLUMNS:
        num = sum(float(w[c][y, x]) * ce[y, x] for y in range(H) for x in range(W))
        den = sum(float(w[c][y, x]) * n[y, x] for y in range(H) for x in range(W))
        out.append(math.exp(num / den) / K if den > 1e-6 else 0.0)
        cells.append(float(w[c].sum()))
    return out, cells


def hide(codes, share, seed=9):
    order = READER.draw(codes.shape, torch.Generator().manual_seed(seed))
    return order, C.corrupt(codes, order, share)


@pytest.fixture(autouse=True)
def every_region(request, monkeypatch):
    """The tiny pictures have 72 codes: their regions are read however few are hidden (but in the floor's own test)."""
    if "floor" not in request.node.name:
        monkeypatch.setattr("rulztrainer.mgit.readings.MIN_HIDDEN", 0.0)


# ---------------------------------------------------------------- the sweep's number


def test_the_floor_a_region_with_few_hidden_codes_gets_no_reading():
    total, count = torch.full((1, 2, 4), 8.0), torch.full((1, 2, 4), 4.0)  # 4 hidden codes a position, mean 2.0
    parts = torch.zeros(7, 2, 4, dtype=torch.uint8)
    parts[0, 0, :4] = 255  # background: 4 positions, 16 hidden codes
    parts[3, 1, :3] = 255  # a face of 3 positions: 12
    (got,), (cells,) = region_perplexities(total, count, [parts], K)
    assert got[COLUMNS.index("background")] == pytest.approx(math.exp(2.0) / K)
    assert got[COLUMNS.index("face")] == 0.0 and cells[COLUMNS.index("face")] == pytest.approx(3.0)


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_the_region_reading_is_the_slow_loop_over_the_hidden_codes(model, share):
    codes, (embeds, mask) = codes_of(), text_of()
    _, given = hide(codes, share)
    parts = [soft_parts(1), soft_parts(2)]
    with torch.no_grad():
        states = model(given, torch.full((2,), share * 1000.0), embeds, mask)
        got, cells = READER.region_readings(model, states, given, None, codes, parts)
    for b in range(2):
        want, area = slow_region_readings(model, states, given, codes, b, parts[b])
        assert got[b] == pytest.approx(want, rel=1e-6) and cells[b] == pytest.approx(area, rel=1e-5)
        assert all(v > 0 for v in got[b])


def test_a_known_code_does_not_count_and_nothing_is_scaled_by_the_share(model):
    codes, (embeds, mask) = codes_of(), text_of()
    _, given = hide(codes, 0.5)
    parts = [soft_parts(1), soft_parts(2)]
    with torch.no_grad():
        states = model(given, torch.full((2,), 500.0), embeds, mask)
        first, _ = READER.region_readings(model, states, given, None, codes, parts)
        other = codes.clone()
        known = given >= 0
        other[known] = (other[known] + 7) % K  # a different code wherever the model was told the code
        assert not torch.equal(other, codes)
        second, _ = READER.region_readings(model, states, given, None, other, parts)
    assert first == second
    # the share does not scale it: the same states read the same however the picture was cut up
    _, again = hide(codes, 0.5)
    assert torch.equal(again, given)


def test_a_region_with_no_hidden_code_reads_zero(model):
    codes, (embeds, mask) = codes_of(1), text_of(1)
    _, given = hide(codes, 0.25)
    open_positions = [(y, x) for y in range(H) for x in range(W) if not bool((given[0, :, y, x] < 0).any())]
    assert open_positions, "the share must leave a position whole"
    parts = torch.zeros(7, H, W, dtype=torch.uint8)
    for y, x in open_positions:
        parts[3, y, x] = 255  # the face lies only where nothing is hidden
    shut = [(y, x) for y in range(H) for x in range(W) if (y, x) not in open_positions]
    for y, x in shut:
        parts[0, y, x] = 255
    with torch.no_grad():
        states = model(given, torch.full((1,), 250.0), embeds, mask)
        got, cells = READER.region_readings(model, states, given, None, codes, [parts])
    face = COLUMNS.index("face")
    assert got[0][face] == 0.0 and cells[0][face] == len(open_positions)
    assert got[0][COLUMNS.index("background")] > 0.0
    assert got[0][COLUMNS.index("hair")] == 0.0 and cells[0][COLUMNS.index("hair")] == 0.0


def test_a_parts_map_of_another_size_or_none_reads_none(model):
    codes, (embeds, mask) = codes_of(), text_of()
    _, given = hide(codes, 0.5)
    with torch.no_grad():
        states = model(given, torch.full((2,), 500.0), embeds, mask)
        wrong = torch.zeros(7, H + 1, W, dtype=torch.uint8)
        got, cells = READER.region_readings(model, states, given, None, codes, [None, wrong])
    assert got == [None, None] and cells == [None, None]


def pictures(n, seed=20, parted=True):
    out = []
    for i in range(n):
        g = torch.Generator().manual_seed(seed + i)
        lat = torch.randint(0, K, (1, G, H, W), generator=g).float()
        emb = torch.randn(1, 4 + i % 2, tiny.DIM, generator=g)
        out.append({"key": f"pic{i}.png", "held": False, "parts": soft_parts(seed + i),
                    "load": (lambda lat=lat, emb=emb: (lat, emb, torch.ones(1, emb.shape[1], dtype=torch.bool)))})
    return out


def test_the_sweep_draws_the_same_order_in_every_sweep_and_batching_moves_nothing(model):
    RS.clear_cache()
    chosen = pictures(3)
    again = RS.forward_readings(model, "cpu", chosen, reader=READER)
    assert again == RS.forward_readings(model, "cpu", chosen, reader=READER)  # the cache, then the order again
    RS.clear_cache()
    assert again == RS.forward_readings(model, "cpu", chosen, reader=READER)  # drawn anew: the same order, bit for bit
    for i, pr in enumerate(chosen):
        o = RS.fixed_noise(pr["key"], 1, (1, G, H, W), READER)
        assert torch.equal(o, RS.fixed_noise(pr["key"], 1, (1, G, H, W), READER))
        assert torch.equal(o[0].flatten().sort().values, torch.arange(G * H * W).float())  # a permutation of the codes
    # one picture on its own against the same picture in a batch (texts of two lengths are batched apart)
    for pr in chosen:
        RS.clear_cache()
        alone = RS.forward_readings(model, "cpu", [pr], reader=READER)[pr["key"]]
        for level in range(3):
            for a, b in zip(alone[level][0], again[pr["key"]][level][0]):
                assert a == pytest.approx(b, rel=1e-5)
            assert alone[level][1] == pytest.approx(again[pr["key"]][level][1], rel=1e-6)


def test_the_sweep_reads_each_level_with_that_share_hidden_and_matches_the_slow_loop(model):
    RS.clear_cache()
    pr = pictures(1)[0]
    got = RS.forward_readings(model, "cpu", [pr], reader=READER)[pr["key"]]
    codes, embeds, mask = pr["load"]()
    for i, share in enumerate(RS.SIGMAS):
        order = RS.fixed_noise(pr["key"], i, codes.shape, READER)
        given = C.corrupt(codes, order, share)
        assert int((given < 0).sum()) == round(share * codes.numel())
        with torch.no_grad():
            states = model(given, torch.full((1,), share * 1000.0), embeds, mask)
        want, area = slow_region_readings(model, states, given, codes, 0, pr["parts"])
        assert got[i][0] == pytest.approx(want, rel=1e-5) and got[i][1] == pytest.approx(area, rel=1e-5)


def test_a_cache_entry_of_noise_is_not_taken_for_a_code_order(model):
    RS.clear_cache()
    pr = pictures(1)[0]
    pr["latent_path"] = pr["text_path"] = None
    plain, _ = RS._cache_identity(pr, RS.SIGMAS)
    mine, _ = RS._cache_identity(pr, RS.SIGMAS, READER)
    assert plain != mine


def test_code_numbers_that_bf16_cannot_hold_survive_the_sweeps_cache_and_batch():
    codes = torch.tensor([12345.0, 63999.0, 32769.0, 257.0, 0.0, 1.0])[torch.arange(2 * G * H * W) % 6].view(2, G, H, W)
    emb, mask = torch.zeros(1, 3, tiny.DIM), torch.ones(1, 3, dtype=torch.bool)
    RS.clear_cache()
    pr = {"key": "big.png", "parts": None, "load": lambda: (codes[:1], emb, mask)}
    data, _ = RS._picture_data(pr, RS.SIGMAS, READER)
    assert data[0].dtype == torch.float32 and torch.equal(data[0], codes[:1])
    batch = torch.cat([data[0], data[0]])
    order = RS.fixed_noise(pr["key"], 1, data[0].shape, READER)
    given, held = READER.corrupt(batch, torch.cat([order] * 2), torch.tensor([0.5, 0.5]))
    known = given != -1
    assert held is None and given.dtype == torch.float32 and torch.equal(given[known], batch[known])
    with pytest.raises(ValueError, match="bfloat16"):  # rounded codes are other codes: refused, not read
        READER.region_readings(SimpleNamespace(codebook_size=64000), None, given, None, batch.to(torch.bfloat16),
                                 [None, None])


# ---------------------------------------------------------------- the maps


def map_probe(codes, embeds, mask, trigger=None):
    return [{"id": "0", "item": FakeItem("pic/0.jpg"), "latents": codes[:1], "embeds": embeds[:1], "mask": mask[:1],
             "trigger": trigger or {}}]


def lora_model(checkpoint, perturb):
    model = M.load_transformer_file(str(checkpoint), "cpu", "none", dtype=torch.float32).eval()
    names = MGIT.lora_module_names(model, MGIT.default_targets, None)
    injected = L.inject_lora(model, 2, 2.0, list(MGIT.default_targets), names=names)
    if perturb:
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for m in injected.values():
                for p in m.adapter_params().values():
                    p.add_(0.05 * torch.randn(p.shape, generator=g))
    return model, injected


def tokens_of(codes, given, share_fn):
    """[h/2, w/2] from per-position hidden codes: share_fn(list of the hidden codes' values in the token) or None."""
    side = 2
    out = torch.zeros(H // side, W // side, dtype=torch.float64)
    mine = {}
    for ty in range(H // side):
        for tx in range(W // side):
            vals = [share_fn(g, ty * side + dy, tx * side + dx) for dy in range(side) for dx in range(side)
                    for g in range(G) if given[0, g, ty * side + dy, tx * side + dx] < 0]
            mine[ty, tx] = vals
    whole = [v for vals in mine.values() for v in vals]
    for (ty, tx), vals in mine.items():
        use = vals or whole
        out[ty, tx] = sum(use) / len(use)
    return out, mine


@pytest.mark.parametrize("perturb", [True, False])
def test_the_maps_are_the_slow_versions_and_effect_is_zero_without_a_lora_output(checkpoint, perturb):
    model, injected = lora_model(checkpoint, perturb)
    codes, (embeds, mask) = codes_of(1), text_of(1)
    maps = TM.TrainingMaps(".", map_probe(codes, embeds, mask, {"ohwx": [1], "gwelt": [3]}), 1, sigmas=(0.5,),
                           reader=READER)
    taps = []
    for block in model.layers:  # the attention by hand: a recorder on every block, no layout and no maps' taps
        block._rz_tap = lambda q, k, taps=taps: taps.append((q.detach().clone(), k.detach().clone()))
    order = maps.noise(0, 0, codes.shape)
    given = C.corrupt(codes, order, 0.5)
    with torch.no_grad():
        states = model(given, torch.full((1,), 500.0), embeds, mask)
        L.set_multiplier(injected, 0.0)
        base = model(given, torch.full((1,), 500.0), embeds, mask)
        taps[len(model.layers):] = []  # (the first forward's blocks only: the next one is the LoRA switched off)
        L.set_multiplier(injected, 1.0)
    for block in model.layers:
        del block._rz_tap
    got = maps._run(model, injected, "cpu", None, True)["0"]["0.5"]
    assert all(not hasattr(b, "_rz_tap") for b in model.layers) and "_rz_taps" not in model.__dict__
    assert set(got) >= {"loss", "effect", "attn", "attn_by"}
    assert (got["loss"]["h"], got["loss"]["w"]) == (H // 2, W // 2)
    # loss: exp(mean cross-entropy over the token's hidden codes) / codebook, an empty token takes the picture's
    ce = lambda g, y, x: -float(guess(model, states, 0, g, y, x)[int(codes[0, g, y, x])])  # noqa: E731
    want, mine = tokens_of(codes, given, ce)
    want = torch.stack([torch.tensor([math.exp(sum(v) / len(v)) / K if v else float("nan") for v in
                                      (mine[ty, tx] for tx in range(W // 2))]) for ty in range(H // 2)])
    whole = math.exp(sum(sum(v) for v in mine.values()) / sum(len(v) for v in mine.values())) / K
    want = torch.where(torch.isnan(want), torch.tensor(whole), want)
    assert got["loss"]["v"] == pytest.approx(want.flatten().tolist(), rel=1e-3)
    # effect: the total variation distance between the two guesses, the mean over the token's hidden codes
    tv = lambda g, y, x: 0.5 * float((guess(model, states, 0, g, y, x).exp()  # noqa: E731
                                      - guess(model, base, 0, g, y, x).exp()).abs().sum())
    want_e, _ = tokens_of(codes, given, tv)
    if perturb:
        assert got["effect"]["v"] == pytest.approx(want_e.flatten().tolist(), rel=1e-3, abs=1e-5)
        assert max(got["effect"]["v"]) > 0
    else:
        assert got["effect"]["v"] == [0.0] * (H // 2 * W // 2)  # nothing changed: exactly 0, not a number near it
    # attention: each block's softmax of the image queries over the caption's keys, head mean, the trigger's columns
    length = embeds.shape[1]
    shares = {"ohwx": [1], "gwelt": [3]}
    for word, cols in list(shares.items()) + [("", [1, 3])]:
        acc = 0
        for q, k in taps:
            d = q.shape[-1]
            probs = torch.softmax(q[:, :, length:] @ k[:, :, :length].transpose(-1, -2) / math.sqrt(d), dim=-1)
            acc = acc + probs.mean(1)[0][:, cols].sum(-1)
        acc = (acc / len(taps)).view(H // 2, W // 2)
        have = got["attn"] if word == "" else got["attn_by"][word]
        assert have["v"] == pytest.approx(acc.flatten().tolist(), rel=2e-3, abs=1e-6)


def test_a_capture_changes_nothing_of_the_model_or_the_global_random_stream(checkpoint, tmp_path):
    model, injected = lora_model(checkpoint, True)
    model.train()
    codes, (embeds, mask) = codes_of(1), text_of(1)
    maps = TM.TrainingMaps(tmp_path, map_probe(codes, embeds, mask), 1, sigmas=(0.25, 0.75), reader=READER)
    maps.start(0, resume=False)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    maps.capture(0, 0.0, model, injected, "cpu")
    assert torch.equal(torch.rand(3), want) and model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())
    assert all(m.multiplier == 1.0 for m in injected.values())


def test_the_levels_are_named_for_hidden_codes_in_probes_json_and_only_for_this_family(checkpoint, tmp_path):
    import json

    codes, (embeds, mask) = codes_of(1), text_of(1)
    maps = TM.TrainingMaps(tmp_path / "a", map_probe(codes, embeds, mask), 1, reader=READER)
    maps.start(0, resume=False)
    meta = json.loads((TM.maps_dir(tmp_path / "a") / "probes.json").read_text(encoding="utf-8"))
    assert meta["sigma_labels"] == {"0.25": "25% of the codes hidden (detail)", "0.5": "50% of the codes hidden",
                                    "0.75": "75% of the codes hidden (layout)"}
    assert TM.sigma_label("0.25", meta["sigma_labels"]) == "25% of the codes hidden (detail)"
    assert TM.sigma_label("0.25") == "Low noise (detail)"
    assert TM.sigma_options(meta["sigma_labels"])["0.75"] == "75% of the codes hidden (layout)"
    assert TM.level_noun(meta["sigma_labels"]) == "Hidden" and TM.level_noun(None) == "Noise"
    own = meta["sigma_labels"]
    assert TM.shared_labels([own, own]) == own and TM.shared_labels([None, None]) is None and TM.shared_labels([]) is None
    mixed = TM.shared_labels([own, None])
    assert TM.level_noun(mixed) == "Level" and TM.sigma_options(mixed)["0.25"] == "Low (detail)"
    maps.capture(0, 0.0, M.load_transformer_file(str(checkpoint), "cpu", "none", dtype=torch.float32).eval(), {}, "cpu")
    assert TM.read(tmp_path / "a")["sigma_labels"] == meta["sigma_labels"]
    plain = TM.TrainingMaps(tmp_path / "b", map_probe(codes, embeds, mask), 1)  # another family: nothing new
    plain.start(0, resume=False)
    assert "sigma_labels" not in json.loads((TM.maps_dir(tmp_path / "b") / "probes.json").read_text(encoding="utf-8"))
    assert MGIT.reader().sigma_labels == READER.sigma_labels and MGIT.reader().level_noun == "hidden share"


def test_the_tap_is_free_when_unarmed_and_forward_image_never_taps(model):
    codes, (embeds, mask) = codes_of(1), text_of(1)
    _, given = hide(codes, 0.5)
    with torch.no_grad():
        plain = model(given, torch.full((1,), 500.0), embeds, mask)
        calls = []
        for block in model.layers:
            block._rz_tap = lambda q, k: calls.append(1)
        again = model(given, torch.full((1,), 500.0), embeds, mask)
        for block in model.layers:
            del block._rz_tap
    assert torch.equal(plain, again) and len(calls) == len(model.layers)  # a tap only looks
