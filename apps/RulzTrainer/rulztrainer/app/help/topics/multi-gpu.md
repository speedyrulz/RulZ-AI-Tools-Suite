---
id: multi-gpu
title: Choosing GPUs and using a second GPU
group: Train
families:
- all
settings:
- device
- devices
- multi_gpu
- split_plan
- dp_balance
- parallel_jobs
- probe_async
- probe_device
- sample_async
- maps_async
- sweep_async
- sweep_split
- text_encoder_device
- remote_render
replaces: []
dropped: []
summary: Pick the training GPU, train on several GPUs (data parallel or model split), and move probes, samples, maps and sweeps to a second GPU.
---
These settings decide which GPU does which job. Use them when your PC has more than one GPU. For the unequal-speed case see [Unequal GPUs](topic:unequal-gpus). For probes on the second GPU see [Probes on the second GPU](topic:probes-second-gpu).

## One GPU

[Training GPU](setting:device) (default `cuda:0`) is the GPU that trains. Pick the one with the most memory. Pick an RTX 50 card to use native FP4 (see [Quantization](topic:quantization)). It shows when [Multi-GPU](setting:multi_gpu) is off.

## Several GPUs

[Multi-GPU](setting:multi_gpu) has three values:

- `off` (default): a single GPU.
- `data_parallel`: a model copy per GPU. Each trains its own images and the LoRA gradients are averaged. About 1.7x to 2x throughput.
- `model_split`: blocks divided across GPUs. Half the memory per GPU, not faster.

[Devices](setting:devices) lists the GPUs, comma separated, for example `cuda:0,cuda:1`. The first is the primary. With `model_split`, [Split plan](setting:split_plan) sets which blocks go where; empty balances them. With `data_parallel`, [Data parallel balance](setting:dp_balance) splits steps by GPU speed. [Split samples, probes and caching across GPUs](setting:parallel_jobs) shares those jobs across the GPUs (default on). With `model_split` the training model spans the GPUs, so samples and probes are split only when a separate sampling model is set.

SDXL cannot use `model_split` (the UNet cannot be split across GPUs here); use `off` or `data_parallel`. Wan 2.2 A14B (T2V and I2V) trains two experts that swap through the GPU, so only `off` works.

## A second GPU for side jobs

With one GPU training and the other idle, a second process with a copy of the model can do side jobs while training goes on. Each has its own switch, and you can combine them. They share these conditions: Multi-GPU off, no race, no full fine-tune. Results act up to one interval late, on the weights they were taken from.

- [Render probes on the second GPU](setting:probe_async)
- [Render samples on the second GPU](setting:sample_async) (experimental, never run on a real GPU yet)
- [Training maps on the second GPU](setting:maps_async) (experimental, never run on a real GPU yet)
- [Region sweeps on the second GPU](setting:sweep_async) (experimental, never run on a real GPU yet)
- [Split the region sweeps with the training GPU](setting:sweep_split) (experimental, never run on a real GPU yet; needs `sweep_async`)

[Probe GPU](setting:probe_device) names the second GPU; empty takes the first of Devices that is not the training GPU.

## Other jobs

[Text encoder device (caching)](setting:text_encoder_device) says where the text encoder runs while captions are cached. `auto` splits it across the GPUs and the CPU as needed.

[Remote render](setting:remote_render) hands samples and probes to a render helper on your PC when one is connected. It is set by the vast.ai send flow.
