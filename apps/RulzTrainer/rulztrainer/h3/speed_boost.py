"""Speed boost for MiniMax-H3-Image sample renders (`sample_speed_boost`): the first steps of a render run on a latent
half as wide and half as high, then the latent is grown to full size and the remaining steps run at full size.

Why it works, in plain words: at the start of a render the picture is mostly noise and only its coarse shapes (the low
spatial frequencies) are being decided. Those shapes fit on a smaller grid, and a step on a quarter of the tokens costs
about a quarter of a full step. So the early steps run small. Shrinking keeps only the low frequencies of the latent (a
2-D DCT, top-left block); growing puts them back and fills the new high frequencies with fresh noise at the current
noise level. The grown latent is rescaled so that, at the new noise level, picture and noise have the right strength
again (see `grow`).

The approach comes from SPEED ("Spectral Progressive Diffusion", Xiao, Chao, Yariv, Wetzstein, 2026), as used by the
ComfyUI node LC Speed Boost (ComfyUI_LC123_nodes, MIT licence, (c) 2026 lonecatone23) and by the Fizgig trainer. The
code in this file is RulZ's own, written from the maths of flow matching, x = (1 - s) * x0 + s * eps with eps unit
white noise; no code was copied.

Everything here is plain tensor maths on CPU or GPU tensors; the sampler (h3image/sampler.py) decides when to call it."""
from __future__ import annotations

import math

import torch

_DCT_CACHE: dict[int, torch.Tensor] = {}


def _dct(n: int) -> torch.Tensor:
    """The orthonormal DCT-II matrix D [n, n] (float64, CPU): D[k, i] = sqrt(2/n) cos(pi (2i+1) k / 2n), row 0 scaled by
    1 / sqrt(2). D @ D.T = I, so the transform keeps unit white noise unit white noise."""
    d = _DCT_CACHE.get(n)
    if d is None:
        k = torch.arange(n, dtype=torch.float64)[:, None]
        i = torch.arange(n, dtype=torch.float64)[None, :]
        d = math.sqrt(2.0 / n) * torch.cos(math.pi * (2 * i + 1) * k / (2 * n))
        d[0] = d[0] / math.sqrt(2.0)
        _DCT_CACHE[n] = d
    return d


def _spec(x: torch.Tensor) -> torch.Tensor:
    """The 2-D DCT of the last two dims, in float32 (D_h @ x @ D_w^T)."""
    dh, dw = _dct(x.shape[-2]).to(x.device, torch.float32), _dct(x.shape[-1]).to(x.device, torch.float32)
    return dh @ x.float() @ dw.T


def _unspec(c: torch.Tensor) -> torch.Tensor:
    """The inverse of _spec (D_h^T @ c @ D_w), float32."""
    dh, dw = _dct(c.shape[-2]).to(c.device, torch.float32), _dct(c.shape[-1]).to(c.device, torch.float32)
    return dh.T @ c.float() @ dw


def half_size(h: int, w: int) -> tuple[int, int]:
    """The small grid: each side halved and rounded to an even number (H3 tokens cover 2 x 2 latent cells), at least 2:
    max(2, 2 * round(n / 4)). 64 -> 32, 6 -> 4 (Python rounds 1.5 to 2), 2 -> 2."""
    return tuple(max(2, 2 * round(n / 4)) for n in (int(h), int(w)))


def boost_steps(n: int) -> int:
    """How many of n steps run small: max(2, n // 3), never more than n - 1, and 0 when n < 2."""
    n = int(n)
    return 0 if n < 2 else min(max(2, n // 3), n - 1)


def shrink(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """x [..., H, W] on the small grid [..., h, w]: the top-left h x w block of its spectrum, inverse-transformed at
    h x w. Unit white noise stays unit white noise (the transform is orthonormal); a smooth picture comes out
    r = sqrt(H * W / (h * w)) times as strong."""
    return _unspec(_spec(x)[..., :h, :w])


def grow(y: torch.Tensor, H: int, W: int, s: float, gen: torch.Generator) -> tuple[torch.Tensor, float]:
    """y [..., h, w] (at noise level s) on the full grid [..., H, W]: y's spectrum in the top-left of an H x W
    spectrum, the rest standard-normal noise times s drawn from the CPU generator `gen`, inverse-transformed at H x W.
    The noise part is white at level s again, but the picture part is 1 / r as strong (r = sqrt(H * W / (h * w))), so
    it is rescaled: k = r / (1 + (r - 1) * s). Returns (k * grown, k * s): the latent and its new noise level (<= 1,
    and equal to s when s is 0 or 1)."""
    h, w = y.shape[-2:]
    r = math.sqrt((H * W) / (h * w))
    spec = torch.randn((*y.shape[:-2], H, W), generator=gen, dtype=torch.float32) * float(s)
    spec = spec.to(y.device)
    spec[..., :h, :w] = _spec(y)
    k = r / (1.0 + (r - 1.0) * float(s))
    return k * _unspec(spec), k * float(s)
