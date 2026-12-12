---
id: weight-noise
title: Weight noise
group: Train
families:
- all
settings:
- weight_noise
- weight_noise_mode
- weight_noise_bound_norm
replaces: []
dropped: []
summary: Adds small random noise to the adapter's weights after every optimizer step. Ported from ai-toolkit-perceptual and not yet measured here.
---
Weight noise adds small random Gaussian noise to the adapter's own weights after every optimizer step. ai-toolkit-perceptual, where it comes from, reports better likeness and less overcooking on small datasets. It is not yet measured in RulZ AI Trainer, so race it before relying on it.

## Settings

**Weight noise sigma** (`weight_noise`, default 0 = off, range 0 to 0.1). 0.0125 (relative) is the port's pick.

**Weight noise mode** (`weight_noise_mode`, default `relative`):

- `relative`: the noise is sigma times each weight tensor's own size (RMS), so a LoRA-up that has not learned yet gets none until it does.
- `absolute`: sigma as it is, on every tensor.

**Keep weight norm** (`weight_noise_bound_norm`, off): after the noise, scales each weight tensor back to the norm it had before it. The noise moves the weights but cannot grow them. Relative noise alone can let the norm drift up over a long run.

## Where it works

It works on LoRA and LoKr. It has no effect on a fine-tune, OFT or BOFT, and is skipped with HRA and not taken by `prodigyplus`. See [Adapters](topic:adapters) and [Optimizers](topic:optimizers).
