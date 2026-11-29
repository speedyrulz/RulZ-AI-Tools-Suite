"""int8 base weights for the ACE-Step decoder (the 16 GB path): frozen DiT Linear layers stored quantized."""
from torch import nn

from ...common.quant import quantize_module_linears

# The DiT blocks are named "layers.<i>." in the decoder (AceStepDiTModel). Their attention and MLP projections are
# the bulk of the decoder and are quantized: self- and cross-attention q/k/v/o (k and v are 1024 x 2048 on the 2B
# model, still 1024 wide in the smallest dimension, so min_dim 1024 keeps them) and the MLP gate/up/down (2048 x 6144).
# Left in bf16, on purpose:
#   - the timestep embedders (linear_1 is 256 wide, time_proj 2048 -> 12288): small, and every step's conditioning
#     runs through them, so a rounding error there hits all layers at once;
#   - condition_embedder (2048 x 2048) and the input/output convolutions: the entry and exit of the network, a few
#     megabytes saved for the most sensitive path;
#   - the norms, scale-shift tables and biases: not Linear layers, or too small to matter.
QUANT_MIN_DIM = 1024
QUANT_PREFIX = "layers."


def quantize_decoder(decoder: nn.Module, work_device=None, fmt: str = "int8") -> int:
    """Quantize the decoder's DiT block Linear layers in place (frozen base weights). Returns the number of layers.

    Each layer is quantized on `work_device` (the GPU when given, so the quantizing is fast) and then moved back to
    the device its bf16 weight was on, so a decoder still on the CPU stays on the CPU and a bf16 copy never reaches
    the GPU. Call it before the decoder moves to the GPU and before any adapter is injected.
    """
    return quantize_module_linears(decoder, fmt, min_dim=QUANT_MIN_DIM,
                                   name_filter=lambda name: name.startswith(QUANT_PREFIX),
                                   work_device=work_device)
