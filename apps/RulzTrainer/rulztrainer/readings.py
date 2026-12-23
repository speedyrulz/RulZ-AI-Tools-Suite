"""How the region sweeps and the training maps read a model: what they hide the picture with, what they hold the model's
answer to, and how that answer becomes a number per region or a map per cell.

Both read the model at fixed levels with fixed random draws, without a gradient, and both used to write the noise
formula themselves (regionsweep._forward_chunk, trainmaps.TrainingMaps._run). That formula is a family's own: a
flow-matching model mixes Gaussian noise into the picture and answers with noise - picture, and Ostris MGIT hides
picture codes and guesses them. So a family hands its reader to the two (Arch.reader), and neither caller
knows which one it has.

A reader has these methods (the default's, below, is the arithmetic the two callers had, moved and not changed):

    draw(shape, generator)                     what the picture is spoiled with, from the caller's own generator
    corrupt(latents, noise, sigma)             -> (what the model is given, what its answer is held to)
    read_out(out)                              the model's answer as the readings want it
    region_readings(model, out, given, held, latents, parts)
                                               -> (readings, cells) per picture of the chunk, COLUMNS order: a sweep
    loss_map(model, out, given, held, latents) -> an [h, w] map of what is still wrong: the maps' "loss"
    effect_map(model, out, other, given, latents)
                                               -> an [h, w] map of how far two answers are apart: the maps' "effect"

and two words for the logs and the viewers: level_noun ("noise level") and sigma_labels (None: the viewers' own names).
The readings of the other families are what they always were, bit for bit (tests/test_default_reader.py).
"""
from __future__ import annotations


class Reader:
    """The flow-matching families' reading: Gaussian noise, (1 - sigma) x0 + sigma noise in bf16, the answer held to
    noise - x0. A reading is the mean squared error per region; a map is the squared error per latent cell."""

    name = "noise"
    level_noun = "noise level"
    sigma_labels: dict[str, str] | None = None  # (the viewers' own: "Low noise (detail)" ...)

    def draw(self, shape, generator):
        """Unit Gaussian noise of `shape` from `generator` (the caller's, seeded per picture and per level)."""
        import torch

        return torch.randn(shape, generator=generator)

    def corrupt(self, latents, noise, sigma):
        """(the noised latents in bf16, noise - latents). sigma: a number (one map level) or a [B] tensor, one level per
        row (a sweep's chunk): each is mixed in as the caller always did."""
        import torch

        scale = sigma.view(-1, *([1] * (latents.ndim - 1))) if torch.is_tensor(sigma) else sigma
        return ((1 - scale) * latents + scale * noise).to(torch.bfloat16), noise - latents

    def read_out(self, out):
        return out.float()

    def region_readings(self, model, out, given, held, latents, parts: list):
        """([losses per picture], [cells per picture]): each picture's mean squared error inside each of
        regionwatch.COLUMNS and the regions' size in cells, None for a picture whose parts map does not fit."""
        from .regionwatch import region_losses

        err = (self.read_out(out) - held).pow(2)
        if err.dim() != 4:
            raise RuntimeError("the model's prediction is not a latent grid")
        losses, cells = [], []
        for i, p in enumerate(parts):
            one, size = region_losses(err[i:i + 1], [p])
            losses.append(one[0])
            cells.append(size[0])
        return losses, cells

    def loss_map(self, model, out, given, held, latents):
        """The squared error laid out on the picture's cells, an (h, w) map (first picture)."""
        from .trainmaps import to_map

        return to_map((out - held).pow(2), latents)

    def effect_map(self, model, out, other, given, latents):
        """|out - other| laid out on the picture's cells, an (h, w) map (first picture)."""
        from .trainmaps import to_map

        return to_map((out - other).abs(), latents)


DEFAULT = Reader()


def reader_of(arch) -> Reader:
    """The arch's reader (Arch.reader); the default one for anything standing in for an arch."""
    make = getattr(arch, "reader", None)
    return make() if callable(make) else DEFAULT
