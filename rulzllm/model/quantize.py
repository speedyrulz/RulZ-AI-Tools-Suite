"""Quantize the frozen base's decoder Linears with RulZ AI Trainer's quant module (rulzllm.common.quant).

    bf16  nothing changes
    int8  W8A8: activations go to int8 per token and multiply the stored int8 weight (torch._int_mm) on CUDA; the
          backward is exact (bf16 grad_x against the stored weight). On the CPU the weight is dequantized per call.
    4bit  nvfp4 storage (fp4 e2m1 codes + fp8 block scales), unpacked to bf16 on the fly in forward and backward.
          Native FP4 matmul is switched OFF, so both card generations (RTX 4060 Ti and 5060 Ti) run the same math.

Only Linears inside the decoder layers are quantized (attention, MLP, linear-attention projections). The embeddings,
the norms and `lm_head` stay in the load dtype: `lm_head` is an nn.Linear above the size cut and would otherwise be
quantized, which on a tied model would also quantize the embedding. Linears whose smaller side is below `min_dim`
stay unquantized: RulZ AI Trainer's rule (`quant.can_quantize`, 1024 by default), since a small matrix saves little
and loses relatively more. Tests pass a smaller `min_dim` so the tiny models quantize at all.
"""
from __future__ import annotations

from torch import nn

from rulzllm.common import quant

from .seam import find_decoder

QUANT_FORMATS = {"bf16": "none", "int8": "int8", "4bit": "nvfp4"}
MIN_DIM = 1024  # RulZ AI Trainer's can_quantize default


def quant_format(base_format: str) -> str:
    """The rulzllm.common.quant format name of a config `model.base_format`."""
    try:
        return QUANT_FORMATS[base_format]
    except KeyError:
        raise ValueError(f"base_format must be one of {', '.join(QUANT_FORMATS)}, got {base_format!r}") from None


def is_linear_like(m: nn.Module) -> bool:
    """A Linear our LoRA can wrap: nn.Linear or a RulZ QuantLinear."""
    return isinstance(m, (nn.Linear, quant.QuantLinear))


def quantized_modules(model: nn.Module) -> dict[str, quant.QuantLinear]:
    """{module path: QuantLinear} of every quantized Linear in `model`."""
    return {n: m for n, m in model.named_modules() if isinstance(m, quant.QuantLinear)}


EXPERT_TENSORS = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")


def expert_parameters(model: nn.Module) -> list[str]:
    """Fused routed-expert weights (MoE) inside the decoder layers: 3-D parameters of an `experts` module or named
    like HF's fused expert tensors (gate_up_proj [E, 2I, H], down_proj [E, H, I]). Not every 3-D parameter is one:
    linear attention's conv1d.weight [C, 1, K] is not. M1 neither quantizes nor trains them (M8)."""
    _, _, path = find_decoder(model)
    out = []
    for n, p in model.named_parameters():
        if not n.startswith(path + ".") or p.dim() != 3:
            continue
        mod, _, leaf = n.rpartition(".")
        if mod.rsplit(".", 1)[-1] == "experts" or ".experts." in f".{mod}." or leaf in EXPERT_TENSORS:
            out.append(n)
    return out


def quantize_decoder(model: nn.Module, base_format: str, *, min_dim: int = MIN_DIM, log=None) -> int:
    """Replace the eligible decoder-layer Linears of `model` (in place, on the device they are on: the CPU at load)
    with QuantLinear in the format of `base_format`. Returns the number of Linears quantized (0 for bf16)."""
    fmt = quant_format(base_format)
    if fmt == "none":
        return 0
    _, _, path = find_decoder(model)
    prefix = path + "."
    n = quant.quantize_module_linears(model, fmt, min_dim=min_dim, name_filter=lambda name: name.startswith(prefix))
    if fmt == "nvfp4":
        quant.configure_nvfp4(model, native=False)  # storage only: dequantized on the fly, runs on both cards
    experts = expert_parameters(model)
    if log is not None:
        log.info("Quantized %d decoder Linears to %s (min_dim %d)", n, fmt, min_dim)
        if experts:
            log.warning("%d fused expert tensors stay unquantized (MoE is not part of M1)", len(experts))
    return n


def configure_loaded(model: nn.Module) -> None:
    """The run-time settings every QuantLinear must have, whatever built it (quantize_decoder or a prepared base):
    nvfp4 layers dequantize (native FP4 off, so both card generations run the same math); int8 layers keep
    RulZ AI Trainer's defaults (W8A8 forward on CUDA, exact bf16 backward)."""
    quant.configure_nvfp4(model, native=False)
