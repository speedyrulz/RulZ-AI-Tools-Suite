"""int8 base weights for the ACE-Step decoder: the quantized layers, their output, their memory, and the adapters on top."""
import pytest
import torch
from torch import nn

from rulzmusic.common.lora import LoRALinear, inject_lora
from rulzmusic.common.quant import QuantLinear
from rulzmusic.families.acestep15.quantize import QUANT_MIN_DIM, quantize_decoder

W = 1024  # the 2B DiT's attention and MLP projections are at least this wide, so min_dim 1024 accepts them


class Block(nn.Module):
    """A DiT-like block: an attention-style projection and an MLP pair, both wide enough to quantize."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(W, 2 * W)
        self.gate_proj = nn.Linear(W, 2 * W)
        self.down_proj = nn.Linear(2 * W, W)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.q_proj(x))


class TinyDecoder(nn.Module):
    """Stands in for AceStepDiTModel: DiT blocks under `layers.`, plus the layers that must stay bf16."""

    def __init__(self):
        super().__init__()
        self.time_embed = nn.Linear(256, W)  # timestep embedder: outside `layers.`, stays bf16
        self.layers = nn.ModuleList([Block(), Block()])
        self.condition_embedder = nn.Linear(W, W)  # outside `layers.`, stays bf16

    def forward(self, x):
        for block in self.layers:
            x = block(x)
        return self.condition_embedder(x)


def make_decoder(seed: int = 0) -> TinyDecoder:
    """The same bf16 decoder for a given seed, so a reference and a quantized copy start equal."""
    torch.manual_seed(seed)
    return TinyDecoder().to(torch.bfloat16)


def _nbytes(modules) -> int:
    total = 0
    for m in modules:
        total += sum(t.numel() * t.element_size() for t in m.parameters())
        total += sum(t.numel() * t.element_size() for t in m.buffers())
    return total


def test_min_dim_is_the_default_width():
    assert QUANT_MIN_DIM == 1024


def test_quantize_decoder_replaces_block_linears_and_counts_them():
    dec = make_decoder()
    n = quantize_decoder(dec, work_device=torch.device("cpu"))
    assert n == 6  # q, gate, down in each of the two blocks
    for block in dec.layers:
        assert isinstance(block.q_proj, QuantLinear)
        assert isinstance(block.gate_proj, QuantLinear)
        assert isinstance(block.down_proj, QuantLinear)
    # outside `layers.` nothing is quantized
    assert type(dec.time_embed) is nn.Linear
    assert type(dec.condition_embedder) is nn.Linear


def test_quantize_decoder_keeps_layers_on_their_device():
    dec = make_decoder()
    quantize_decoder(dec)  # no work_device: quantize where the weight is
    for m in dec.modules():
        for t in list(m.parameters()) + list(m.buffers()):
            assert t.device.type == "cpu"


def test_quantized_forward_is_close_to_bf16():
    ref = make_decoder()
    quant = make_decoder()
    quantize_decoder(quant)
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(8, W, generator=gen).to(torch.bfloat16)
    with torch.no_grad():
        y_ref = ref(x).float()
        y_q = quant(x).float()
    rel = ((y_q - y_ref).norm() / y_ref.norm()).item()
    # Measured 0.2 % on this seed. Per-row symmetric int8 rounds each weight by at most half a step (amax / 254), about
    # 0.7 % of a Gaussian row's RMS, and bf16 rounding adds about 0.4 % per op. The 1 % bound leaves a 5x margin.
    assert rel < 0.01, f"relative output error {rel:.4f}"


def test_quantized_blocks_use_about_half_the_memory():
    ref = make_decoder()
    quant = make_decoder()
    quantize_decoder(quant)
    before = _nbytes([ref.layers])
    after = _nbytes([quant.layers])
    # int8 is 1 byte a weight plus one fp32 scale a row (4 / in_features): about 0.50 of bf16 on these shapes
    assert after / before < 0.55, f"{after} / {before}"


@pytest.mark.parametrize("kind, dora", [("lora", False), ("lokr", False), ("lora", True), ("lokr", True)])
def test_adapters_inject_over_quantized_layers_and_train_one_step(kind, dora):
    dec = make_decoder()
    quantize_decoder(dec)
    for p in dec.parameters():  # the base is frozen, as in training
        p.requires_grad_(False)
    x = (torch.randn(4, W, generator=torch.Generator().manual_seed(2))).to(torch.bfloat16)
    with torch.no_grad():
        y_before = dec(x).float()

    injected = inject_lora(dec, rank=4, alpha=4.0, targets=("q_proj", "gate_proj", "down_proj"),
                           kind=kind, factor=8, dora=dora)
    assert len(injected) == 6
    assert all(isinstance(m, LoRALinear) and isinstance(m.base, QuantLinear) for m in injected.values())
    assert all(m.kind == kind and m.dora == dora for m in injected.values())

    # at init the delta is zero (LoRA's up, LoKr's second factor, DoRA's magnitude = ||W||): the output is unchanged
    with torch.no_grad():
        y_init = dec(x).float()
    assert ((y_init - y_before).norm() / y_before.norm()).item() < 1e-2

    adapter = {id(p): (name, p) for m in injected.values() for name, p in m.adapter_params().items()}
    assert adapter, "no adapter tensors"
    base_params = {n: p.detach().clone() for n, p in dec.named_parameters() if id(p) not in adapter}
    base_buffers = {n: b.detach().clone() for n, b in dec.named_buffers()}
    adapter_before = {k: p.detach().clone() for k, (_, p) in adapter.items()}

    opt = torch.optim.Adam([p for _, p in adapter.values()], lr=1e-2)
    loss = dec(x).float().pow(2).mean()
    loss.backward()
    opt.step()

    # only the adapter tensors moved: the quantized base and the bf16 layers are untouched
    for n, p in dec.named_parameters():
        if id(p) in adapter:
            continue
        assert torch.equal(p.detach(), base_params[n]), n
    for n, b in dec.named_buffers():
        assert torch.equal(b, base_buffers[n]), n
    moved = {adapter[k][0] for k, p0 in adapter_before.items() if not torch.equal(adapter[k][1].detach(), p0)}
    assert moved, "the optimizer step moved no adapter tensor"
    assert any("lora_up" in n or "lokr_w2" in n for n in moved)
    if dora:
        assert "dora_scale" in moved
