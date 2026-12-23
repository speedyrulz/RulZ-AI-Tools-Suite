"""LoRA averages worked out in the ingredients' joint basis: the same changes, norms and cosines as the full matrices."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import soup  # noqa: E402


def test_the_small_changes_are_the_full_ones():
    torch.manual_seed(0)
    entries = [(w, ("lora", torch.randn(r, 48), torch.randn(40, r), s)) for w, r, s in ((0.3, 4, 1.0), (0.7, 6, 0.5))]
    small, q_up, q_down = soup._in_small_basis(entries)
    full = [soup.delta_of(e) for _, e in entries]
    for a, b in zip(small, full):
        assert torch.allclose(q_up @ a @ q_down.T, b, atol=1e-5)
        assert torch.isclose(a.norm(), b.norm(), rtol=1e-5)
    assert torch.isclose((small[0] * small[1]).sum(), (full[0] * full[1]).sum(), rtol=1e-4, atol=1e-3)
    avg = sum(w * d for (w, _), d in zip(entries, small))
    want = sum(w * d for (w, _), d in zip(entries, full))
    assert torch.allclose(torch.linalg.svdvals(avg), torch.linalg.svdvals(want)[:10], atol=1e-4)
