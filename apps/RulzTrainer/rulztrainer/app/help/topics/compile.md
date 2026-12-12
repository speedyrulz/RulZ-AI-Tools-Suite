---
id: compile
title: Compile and the compile cache
group: Train
families:
- all
settings:
- compile_model
- compile_cache
- block_swap_compile
replaces:
- Compile
dropped:
- item: '''Model, Advanced'' placement'
  reason: classic layout only
summary: torch.compile makes steps faster after a short warm-up. The compile cache saves the compiled kernels so a new machine with the same setup skips most of the compiling.
---
torch.compile fuses the small operations between the matrix multiplies into fewer GPU kernels, so each step runs faster. It costs a warm-up at the start. The compile cache shortens that warm-up on another machine.

## Compile model

**Compile model** (`compile_model`, default auto):

- Measured at 1 MP on an RTX 5060 Ti: MOSS-Image 26% and Krea 2 12% faster per step, after a warm-up of 25-40 s.
- auto compiles runs of 100 steps or more. It needs triton, which is installed with the requirements.
- With auto, a block that fails to compile then runs uncompiled. With `on`, a failure is not caught that way.
- Block swap turns compile off unless [Compile with block swap](setting:block_swap_compile) is on. See [Block swap](topic:block-swap).

## Compile cache

**Compile cache** (`compile_cache`, default auto) saves the compiled kernels to one file. A new machine with the same GPU model, torch, triton, Python and operating system skips most of the compiling.

Values: auto (the file goes to `models/.rulz_compile`, that is `<models folder>/.rulz_compile`), a folder, or off.

Measured on Qwen-Image 2.1, to step 5:

| System | Without cache | With cache |
| --- | --- | --- |
| Windows | 82 s | 32 s |
| Linux | 52-58 s | 30-37 s |

## On vast.ai

A fresh rental has no cache. Upload a file that a rental made, whose name ends in `-linux.bin`, to your model bucket's `.rulz_compile` folder. A file from a Windows PC does not help there.

See also [Compile model](setting:compile_model), [Compile cache](setting:compile_cache).
