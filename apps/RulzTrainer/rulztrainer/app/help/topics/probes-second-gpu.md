---
id: probes-second-gpu
title: Probes on the second GPU
group: Train
families:
- all
settings:
- probe_async
- maps_async
- sample_async
- sweep_async
- multi_gpu
- probe_every
replaces:
- Probes on the second GPU
dropped:
- item: '''Likeness probes section'' placement'
  reason: classic layout only
summary: With one GPU training and one idle, a copy of the model on the idle GPU renders the likeness probes while training goes on. It pays off when a probe is quicker than the steps between probes.
---
Likeness probes pause training while they render. If you have a second GPU that is idle, **Render probes on the second GPU** (`probe_async`, off) renders them there instead. Use it when training waits a long time for each probe.

## How it works

It starts a second process with a copy of the model on the other GPU. Training pauses only to send the LoRA across, a fraction of a second, instead of for the whole probe. The final probe renders on the training GPU.

The probe's decisions (best checkpoint, early stop, lr control, curriculum) land when it is scored, up to **Probe every** (`probe_every`) steps later. A best checkpoint still saves exactly the weights that were scored.

## When it pays off

It pays off when one probe on the second GPU takes less time than *Probe every* training steps. Measured 10 to 24% faster on Qwen 2.1. With large probes every few steps, training waits for them and it is slower.

The log shows each probe's time as "on cuda:0, in at step N", and at the end of training how long training waited.

## Needs and limits

- One GPU trains and the other is idle: **Multi-GPU** (`multi_gpu`) off. Block swap turns Multi-GPU off.
- The model has to fit the second GPU. If the second GPU runs out of memory, probes go back to the training GPU.
- Not used in a configuration race or a fine-tune.
- Not available for Wan 2.2 A14B: a second GPU would need its own pair of experts.

## Watching the second GPU

While a run uses the second GPU (for probes, samples, training maps or region sweeps), the classic UI's Monitor, in its *Second GPU* tile, shows what it is working on, for which step, what comes next and how many jobs it has done.

## The other second-GPU switches

All three are experimental and have never run on a real GPU.

- **Training maps on the second GPU** (`maps_async`): maps are captured there with a copy of the model you train (its own quantization, LoRA slots and training adapter) and recorded when they come back, up to one interval later. With a separate sampling model, the second GPU holds two models. If the training copy does not fit, maps run on the training GPU as before. Needs Multi-GPU off and no race. See [Training maps](topic:training-maps).
- **Render samples on the second GPU** (`sample_async`): in-loop sample rounds render there (the sampling model, in a separate process). Pictures appear under that step's name when done, up to *Sample every* steps later. Samples before training and the final ones render on the training GPU. It takes precedence over *Render on this PC*. Needs Multi-GPU off, no race and no full fine-tune.
- **Region sweeps on the second GPU** (`sweep_async`): the region sweeps and held-out photos are read there while training goes on, and recorded up to one interval later. The best held-out checkpoint saves exactly the weights that were swept; held-out patience and region steering act then. In a race, sweeps run on the training GPU instead. [Split the region sweeps with the training GPU](setting:sweep_split) divides each sweep between the two GPUs and needs this switch on.

See also [Likeness probes](topic:likeness-probes).
