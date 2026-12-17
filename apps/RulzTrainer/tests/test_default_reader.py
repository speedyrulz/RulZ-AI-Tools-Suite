"""The default reader (readings.py) is the arithmetic the region sweeps and the training maps always did, moved: every
number comes out bit for bit as the formulas written out here (the ones that stood in regionsweep._forward_chunk and
trainmaps.TrainingMaps._run before the reader existed). Another family's readings must not change."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import archs  # noqa: E402
from rulztrainer import readings as R  # noqa: E402
from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer import trainmaps as TM  # noqa: E402
from rulztrainer.regionwatch import region_losses  # noqa: E402
from test_regionsweep import Toy, _probes  # noqa: E402


def test_every_family_but_mgit_reads_with_the_default_and_the_default_has_no_names_of_its_own():
    for name in archs.ARCH_NAMES:
        if name == "ostris_mgit":
            continue
        assert archs.arch_by_name(name).reader() is R.DEFAULT, name
    assert R.DEFAULT.sigma_labels is None and R.DEFAULT.level_noun == "noise level"
    assert R.reader_of(object()) is R.DEFAULT and R.reader_of(None) is R.DEFAULT


def test_the_noise_is_torch_randn_from_the_callers_generator():
    a, b = torch.Generator("cpu").manual_seed(5), torch.Generator("cpu").manual_seed(5)
    assert torch.equal(R.DEFAULT.draw((1, 3, 4, 8), a), torch.randn((1, 3, 4, 8), generator=b))
    assert torch.equal(RS.fixed_noise("k.png", 1, (1, 3, 4, 8)), RS.fixed_noise("k.png", 1, (1, 3, 4, 8), R.DEFAULT))


def test_the_mixing_is_the_old_formula_for_a_level_per_row_and_for_a_number():
    g = torch.Generator("cpu").manual_seed(1)
    latents, noise = torch.randn(3, 3, 4, 8, generator=g), torch.randn(3, 3, 4, 8, generator=g)
    levels = torch.tensor([0.25, 0.5, 0.75])
    scale = levels.view(-1, *([1] * (latents.ndim - 1)))
    given, held = R.DEFAULT.corrupt(latents, noise, levels)  # the sweep's batch
    assert torch.equal(given, ((1 - scale) * latents + scale * noise).to(torch.bfloat16))
    assert torch.equal(held, noise - latents) and given.dtype == torch.bfloat16
    for s in (0.25, 0.5, 0.75):  # the maps' python float
        given, held = R.DEFAULT.corrupt(latents, noise, s)
        assert torch.equal(given, ((1 - s) * latents + s * noise).to(torch.bfloat16))
        assert torch.equal(held, noise - latents)


def test_the_sweeps_readings_are_the_old_loop_bit_for_bit():
    model = Toy()
    with torch.no_grad():
        model.gain.copy_(torch.linspace(0.2, 1.1, model.gain.numel()).view_as(model.gain))
    pictures = _probes(2, 1)
    sigmas = RS.SIGMAS
    got = RS.forward_readings(model, "cpu", pictures)
    for pr in pictures:
        latents, embeds, mask = pr["load"]()
        rows = []
        for i, s in enumerate(sigmas):
            noise = RS.fixed_noise(pr["key"], i, latents.shape)
            levels = torch.tensor([s], dtype=torch.float32)
            scale = levels.view(-1, *([1] * (latents.ndim - 1)))
            noisy = ((1 - scale) * latents + scale * noise).to(torch.bfloat16)
            err = (model(noisy, levels * 1000.0, embeds, mask).float() - (noise - latents)).pow(2)
            losses, cells = region_losses(err[0:1], [pr["parts"]])
            rows.append([losses[0], cells[0]])
        assert got[pr["key"]] == rows
        assert got[pr["key"]] == RS.forward_readings(model, "cpu", [pr], reader=R.DEFAULT)[pr["key"]]


def test_the_maps_are_the_old_formulas_bit_for_bit():
    g = torch.Generator("cpu").manual_seed(2)
    latents = torch.randn(1, 3, 6, 8, generator=g)
    out, base = torch.randn(1, 3, 6, 8, generator=g).to(torch.bfloat16), torch.randn(1, 3, 6, 8, generator=g)
    held = torch.randn(1, 3, 6, 8, generator=g)
    pred = R.DEFAULT.read_out(out)
    assert pred.dtype == torch.float32 and torch.equal(pred, out.float())
    assert torch.equal(R.DEFAULT.loss_map(None, pred, None, held, latents), TM.to_map((pred - held).pow(2), latents))
    assert torch.equal(R.DEFAULT.effect_map(None, pred, base, None, latents), TM.to_map((pred - base).abs(), latents))
