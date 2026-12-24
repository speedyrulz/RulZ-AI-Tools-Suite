"""torch.compile + gradient checkpointing on int8_convrot layers, starting with empty rotation caches.

quant.hadamard_on builds the ConvRot rotation at its first use and caches it. If that build were traced with the first
block, the checkpoint's recomputation would find a full cache and run a different graph than the forward did, and
training would stop with a CheckpointError or an error inside dynamo, by path and torch version (ai-toolkit had the
CheckpointError, fixed in its 59c6624). quant._build_hadamard_on is
kept out of the compiler (_no_compile) to prevent it; without that, these tests fail. The backend partitions the
graphs as inductor does but needs no C++ compiler. Nothing here needs a GPU.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulztrainer import checkpointing as C  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402

BACKEND = "aot_eager_decomp_partition"
DIM = 256


class _Block(nn.Module):
    def __init__(self, int8_matmul, g):
        super().__init__()
        qw = Q.quantize_weight(torch.randn(DIM, DIM, generator=g) * 0.03, "int8_convrot")
        self.lin = L.LoRALinear(Q.QuantLinear(qw, None, int8_matmul=int8_matmul), 8, alpha=8)
        nn.init.normal_(self.lin.lora_down.weight, std=0.05, generator=g)
        nn.init.normal_(self.lin.lora_up.weight, std=0.05, generator=g)

    def forward(self, x):
        return x + nn.functional.gelu(self.lin(x))


def _grads(int8_matmul, compiled, save_attention=False):
    """The LoRA gradients of one checkpointed forward + backward through two blocks."""
    g = torch.Generator().manual_seed(0)
    blocks = [_Block(int8_matmul, g) for _ in range(2)]
    owner = nn.Module()
    owner.save_attention = save_attention
    if compiled:
        for b in blocks:
            b._rz_compiled = True
            b.compile(backend=BACKEND, dynamic=True)
            if save_attention:
                C.compile_save_attention(b, BACKEND)
    # quantizing the weights filled the caches: a run that loads a ready-made int8_convrot file starts without them
    for cache in (Q._HADAMARD, Q._HADAMARD_DEV, Q._MAGIC_CACHE):
        cache.clear()
    # the first block's input needs a gradient, so the layer that builds the rotation is part of the backward: without
    # it, nothing the build changes is saved for the backward and a traced build goes unnoticed
    x = torch.randn(1, 32, DIM, generator=g).bfloat16().requires_grad_(True)
    for b in blocks:
        x = C.checkpointed(owner, b, x)
    x.float().pow(2).mean().backward()
    assert Q._HADAMARD_DEV  # the rotation was built during this pass
    return torch.cat([p.grad.flatten() for b in blocks for p in b.parameters() if p.grad is not None])


@pytest.mark.parametrize("save_attention", (False, True), ids=("plain", "save_attention"))
@pytest.mark.parametrize("int8_matmul", (False, True), ids=("dequantized", "w8a8"))
def test_cold_rotation_cache_under_compile_and_checkpointing(monkeypatch, int8_matmul, save_attention):
    from torch._dynamo.utils import counters

    # the W8A8 path without its CUDA check: its torch fallback, which the compiler does trace
    monkeypatch.setattr(Q, "w8a8_supported", lambda x, qw: qw.fmt == "int8_convrot")
    for name in ("_HADAMARD", "_HADAMARD_DEV", "_MAGIC_CACHE"):
        monkeypatch.setattr(Q, name, {})
    eager = _grads(int8_matmul, compiled=False)
    torch._dynamo.reset()
    counters.clear()
    try:
        got = _grads(int8_matmul, compiled=True, save_attention=save_attention)
        assert counters["stats"]["unique_graphs"] > 0  # the blocks did compile
    finally:
        torch._dynamo.reset()
    assert eager.norm() > 0
    assert (got - eager).norm() / eager.norm() < 0.03  # bf16 rounding only (seen: under 0.01)
