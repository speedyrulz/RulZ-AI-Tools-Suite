---
id: block-swap
title: Block swap and activation offloading
group: Train
families:
- all
settings:
- block_swap
- block_swap_compile
- activation_offload
- gradient_checkpointing
replaces:
- Block swap
dropped:
- item: '''Train tab, Model section, next to the GPU settings'' placement'
  reason: classic layout only
- item: Setting key experiment that the pack attached to this section
  reason: it matched the word 'experimental' and is unrelated
summary: Block swap keeps part of the model in system RAM to fit a smaller card. Activation offloading moves saved activations to RAM. Both trade PCIe traffic for GPU memory.
---
Block swap and activation offloading free GPU memory by moving data to system RAM. Use them when the model does not fit your card. Block swap works on a single GPU only.

## Block swap

**Block swap** (`block_swap`, 0 = off) keeps the frozen weights of that many DiT blocks in system RAM. Each block's weights stream to the GPU just before it runs, and the next block is copied in while the current one computes. The VRAM saved is about the swapped blocks' share of the model, for some speed, depending on the PCIe link.

Measured on Krea 2 int8 with 14 of 28 blocks swapped: the training step's peak went from 10.8 to 7.7 GB at about the same step time. How much time swapping costs depends on how fast the machine copies from system RAM to the card: on four rented RTX 5090s the same 14 blocks made a step from under 1% to 2.7 times slower. Since 4.128.0 the card holds about what the trainer reports (before, it held up to about 2.5 GB more at 14 swapped blocks).

The swapped weights sit in page-locked (pinned) RAM, which the system cannot page out. PyTorch rounds every pinned allocation up to the next power of two, so since 4.158.0 the weights are packed into slabs of 1 GiB and smaller powers of two instead of being pinned one by one: about 3 to 9% more RAM than the weights (int8 and bf16; 1 to 4% for nvfp4), where an int8 MiniMax H3 block used to take 57% more. The log line gives the pinned weights and the page-locked RAM taken. When RAM is short for the slabs, or pinning fails partway, the rest stays in ordinary RAM and still streams, more slowly.

Limits:

- It needs gradient checkpointing.
- It is for a single GPU only.
- It turns torch.compile off, unless **Compile with block swap** is on.
- It is not available for SDXL or Wan 2.2 A14B.

## Compile with block swap (experimental)

**Compile with block swap** (`block_swap_compile`, off by default) compiles each swapped block's forward only. The swap runs outside the compiled part. On an RTX 5090 a run with 14 blocks swapped was 10% faster, as fast as no swap. It is not measured on 16 GB cards.

## Activation offloading (experimental)

**Activation offloading** (`activation_offload`, off by default) sits next to gradient checkpointing. A checkpointed block normally keeps its inputs on the GPU for the backward pass. This option sends them to RAM during the forward and streams them back just before that block is recomputed.

- It frees about 0.8 GB on H3 at 1 MP (an estimate). Use the freed memory to keep activations in more blocks, or to swap fewer blocks.
- The cost is PCIe traffic.
- The memory is free once a block's copy has run, so training waits when it is more than two blocks ahead of the copies. How much memory and time that makes is not measured yet.
- The RAM is locked (it cannot be paged out) while 4 GB stays free. Below that, or when locking fails, further inputs wait in ordinary RAM and the copies are slower. With almost no RAM left they stay on the GPU. The log says so once.
- On an RTX 5090 it cost no speed and gained where the freed memory let more blocks keep their activations. It is not measured on 16 GB cards.

Compare step time and peak memory with a run without it. The log ends every run with its peak RAM.

See also [Training states](topic:training-states) (an out-of-memory retry adds block swap), [Compile](topic:compile).
