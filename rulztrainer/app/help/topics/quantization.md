---
id: quantization
title: Quantization and kernels
group: Train
families:
- all
settings:
- transformer_quant
- text_encoder_quant
- gradient_checkpointing
- checkpoint_keep_blocks
- int8_matmul
- int8_backward
- nvfp4_matmul
- nvfp4_backward
- attention_backend
- device
replaces:
- Quantization
dropped:
- item: '''(Model, Advanced)'' placements of the int8 and nvfp4 compute settings'
  reason: classic layout
- item: '''A configuration race can race the two (nvfp4_backward in a row)'''
  reason: kept in short form; the race itself is another topic
summary: Quantization shrinks the frozen base weights so a model fits and trains fast. This topic covers the quant choices, the int8 and nvfp4 compute modes, kept blocks and the attention kernel.
---
Quantizing stores the frozen base weights in fewer bits. Use it to fit a model on your card and to train faster. Only the frozen base weights are quantized. The LoRA itself always trains in fp32.

## Diffusion model quant and Text encoder quant

**Diffusion model quant** (`transformer_quant`) and **Text encoder quant** (`text_encoder_quant`) take these values:

| Value | What it does |
| --- | --- |
| `auto` | Usually keeps whatever the file already is: bf16 stays bf16, a ComfyUI int8 or nvfp4 file stays quantized. Some families pick by VRAM instead (Qwen-Image 2.1: bf16 with 24 GB or more, int8 from 11 GB, else nvfp4); see the model's own topic. |
| `none` | Dequantizes to bf16. |
| `int8`, `int8_convrot` | Quantize on load to int8. |
| `nvfp4` | Quantizes on load to nvfp4. |

int8 roughly halves the base model weights. nvfp4 uses about a quarter of their bf16 size. The format of a file that is *downloaded* is a different setting: see [Model files](topic:model-files).

## Blocks kept without recompute

**Gradient checkpointing** (`gradient_checkpointing`) runs each block's forward twice per step to save memory. **Blocks kept without recompute** (`checkpoint_keep_blocks`) sits next to it. Kept blocks store their activations and skip the second run, with identical results.

- `-1` (default) measures the largest bucket at the start and keeps as many of the last blocks as fit.
- `0` keeps none.
- A number N keeps the last N.

On 16 GB cards the gain is small, 0 to 4% per step. Cards with more free memory keep more blocks. For moving memory to RAM instead, see [Block swap](topic:block-swap).

## int8 layers compute

**int8 layers compute** (`int8_matmul`) applies to `int8` and `int8_convrot` layers.

- **W8A8** (default): the layer quantizes the activations per token to int8 and runs an int8 x int8 matmul (`torch._int_mm`) on the stored weight. Training is faster than bf16. The extra error is under 1% of the output.
- `dequantize to bf16` (off): the old slow path, about 3x slower than bf16. It is kept for A/B comparison.

**int8 backward** (`int8_backward`) chooses how the gradient runs:

- `bf16` is exact. The weight is widened to bf16 only for the gradient.
- `int8` also quantizes the gradient. It is faster, with about 1% gradient error. In the config it is the default since 4.33.0.

## nvfp4 layers compute

**nvfp4 layers compute** (`nvfp4_matmul`) applies to nvfp4 layers.

- On RTX 50 / Blackwell GPUs, `native FP4` quantizes the activations to NVFP4 as well. It multiplies on the FP4 tensor cores, about 4x faster than a bf16 matmul. This is W4A4, so the forward error is larger than when dequantizing. The backward is exact in bf16.
- GPUs without FP4 tensor cores always dequantize, using a fused kernel.
- Pick the RTX 50 card as the [Training GPU](setting:device) to use it. The log says which GPUs run native.

**nvfp4 backward** (`nvfp4_backward`):

- `bf16` (default) stays exact.
- `FP4` (opt-in) runs the gradient through those layers on the FP4 tensor cores too. It is about 9% faster per step on Krea 2, with noisier gradients (cosine 0.93 to 0.99 to the exact ones).

A configuration race can race the two values of `nvfp4_backward`.

## Attention kernel

**Attention kernel** (`attention_backend`) picks the attention implementation of the diffusion transformer.

- `auto` puts cuDNN's attention first on RTX 40 (Ada) and Blackwell GPUs (RTX 50, B200). There it ran steps 5% to 22% faster at the same loss. Elsewhere it lets PyTorch pick.
- `torch`, `cudnn`, `flash`, `efficient` and `math` put one kernel first.
- The others stay enabled behind it. A call the first kernel cannot take runs on the next.
