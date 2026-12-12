---
id: memory-and-speed
title: Memory and speed settings
group: Train
families:
- all
settings:
- gradient_checkpointing
- checkpoint_keep_blocks
- checkpoint_save_attention
- attention_backend
- int8_matmul
- int8_backward
- fused_lora
- nvfp4_matmul
- nvfp4_backward
- nvfp4_backward_cache
- oom_retries
- transformer_quant
- text_encoder_quant
- activation_offload
- block_swap
- block_swap_compile
- compile_model
- compile_cache
replaces: []
dropped:
- item: Text of the Wan 2.2 A14B, LTX and Ideogram family pages
  reason: they belong to those pages
summary: Gradient checkpointing, kept blocks, the attention kernel and the int8 and FP4 layer options. Each trades memory, speed and accuracy; block swap and compile have their own pages.
---
These settings trade GPU memory, speed and accuracy. Start with the defaults. Change one at a time and compare the step time and peak memory.

## Gradient checkpointing

**Gradient checkpointing** (`gradient_checkpointing`, on) runs each block's forward a second time during the backward pass, so its activations need not be kept: much less memory for more compute. Leave it on unless memory is plentiful.

**Blocks kept without recompute** (`checkpoint_keep_blocks`, default -1 = auto): blocks kept here store their activations instead and skip the recompute, about a third of that block's time, with identical results.

- -1 measures the largest training bucket at the start and keeps as many of the last blocks as the free GPU memory allows. A step that still runs out keeps fewer.
- 0 checkpoints every block.
- On 16 GB cards the gain is small (0 to 4% per step). Cards with more free memory keep more blocks.

**Keep attention outputs** (`checkpoint_save_attention`, off, experimental): checkpointed blocks keep their attention outputs so recomputing skips attention, using extra GPU memory. The automatic kept-block measurement includes that memory. Compiling takes longer; compiled block-swapped blocks use plain checkpointing. Measured 6% faster per step at 2 MP with every block checkpointed (Krea 2, RTX 5090); no gain when most blocks are kept.

**Activation offloading** (`activation_offload`, off, experimental) and **Block swap** (`block_swap`) are on their own page: [Block swap](topic:block-swap). Compile is on [Compile](topic:compile) (`compile_model`, `compile_cache`, `block_swap_compile`).

**Out-of-memory retries** (`oom_retries`, default 3, 0 = off) restarts a run that ran out of memory, on smaller settings, from the newest saved state. See [Training states](topic:training-states).

Not available on SDXL (checkpointing is all or nothing) and, for kept blocks, on Wan 2.2 A14B.

## Attention kernel

**Attention kernel** (`attention_backend`, default `auto`) is the kernel of the DiT blocks. `auto` puts cuDNN first on RTX 40 and RTX 50 cards (and B200), where it measured 5 to 22% faster per step at the same loss, and lets PyTorch pick elsewhere. Other values: `torch` (PyTorch picks), `cudnn`, `flash`, `efficient`, `math` (slow, exact). The others stay enabled behind the chosen one: a call it cannot take runs on the next.

## int8 layers

These apply to `int8` and `int8_convrot` layers (see [Quantization](topic:quantization)).

**int8 layers compute** (`int8_matmul`, on): W8A8 quantizes the activations per token to int8 and multiplies them with the stored int8 weight (`torch._int_mm`), so the weight is never dequantized. About 1.2 to 1.5x faster than bf16 and far faster than the dequantize path, at under 1% extra forward error. Off dequantizes to bf16 (the old slow path, for A/B comparison).

**int8 backward** (`int8_backward`, default `int8` since 4.33.0): `bf16` is exact (the weight is widened to bf16 for the gradient). `int8` also quantizes the gradient: about 1% gradient error, saves the bf16 weight copy in backward, and measured 13 to 18% less step time on an RTX 5090. A 2026-12-02 Krea 2 likeness race showed no loss, within noise.

**Fused LoRA** (`fused_lora`, off; untested on a GPU so far): a plain LoRA on int8 layers only (not DoRA, LoKr or OFT). It adds the LoRA inside the int8 layer's own kernels. Same result up to rounding, a little less memory traffic per layer.

## nvfp4 layers

**nvfp4 layers compute** (`nvfp4_matmul`, on): on RTX 50 (Blackwell) cards, native FP4 quantizes the activations to NVFP4 and multiplies on the FP4 tensor cores. About 4x faster than a bf16 matmul. The forward error grows from about 9.5% to 13% on random data (W4A4). The backward defaults to bf16 (exact); the optional FP4 backward is below. GPUs without FP4 tensor cores (RTX 40 and older) always dequantize. Pick the RTX 50 card as the training GPU to use it.

**nvfp4 backward** (`nvfp4_backward`, default `bf16`): `fp4` quantizes the gradient to NVFP4 with stochastic rounding (unbiased) and runs it on the FP4 tensor cores. Krea 2 on an RTX 5060 Ti: 9% faster per step, LoRA gradients at cosine 0.93 to 0.99 to the exact ones, same loss over 20 steps. The gradients are noisier: compare samples before a final run. A race can race the two.

**Keep FP4 backward weights** (`nvfp4_backward_cache`, off; untested on a GPU so far): FP4 backward only. Keeps each layer's requantized weight on the GPU instead of making it again in every backward: about half a byte more per weight (about 6.8 GB for Krea 2), built before the kept-block memory is measured. Not with full fine-tune or block swap.

## Quantization of the model

**Diffusion model quant** (`transformer_quant`) and **Text encoder quant** (`text_encoder_quant`) are default `auto`, which in general keeps the file's format. Some families choose differently: FIBO and Krea 2 can pick the quantization from the memory available, and LTX-2.5 has its own choice. Details on [Quantization](topic:quantization).
