---
id: wan-2-2-a14b
title: Wan 2.2 A14B
group: Models
families:
- wan-2-2-a14b
settings:
- model_source
- transformer_file
- transformer_file_2
- wan_experts
- expert_switch_every
- transformer_quant
- optimizer
- sample_start_images
- turbo_lora
- turbo_lora_2
- resume_force
replaces:
- Wan 2.2 A14B
dropped:
- item: Setting keys keel_face_gain, timestep_sampling, isolation, training_maps, training_maps_images, experiment and remote_render are mentioned only in the 'not available' or 'ignored' lists
  reason: they are not explained here
summary: Train LoRAs on both experts of Wan 2.2 A14B (T2V or I2V, two 14B experts). Covers files, memory, expert switching, samples with the Lightning LoRAs and what is unavailable. Experimental.
---
Wan 2.2 A14B uses two 14B, 40-block experts of the same shape: a high-noise expert for the early, noisy steps and a low-noise expert for the later steps. They switch at noise level 0.875 (T2V) or 0.9 (I2V). Apache-2.0, not gated. Experimental.

Pick `Wan 2.2 T2V-A14B` (`wan22_14b`) for text-to-video or `Wan 2.2 I2V-A14B` (`wan22_14b_i2v`) for image-to-video. Not yet tested on the real models or loaded in ComfyUI (checkrun cases `wan22_14b_stills`, `wan22_14b_clips`, `wan22_14b_i2v_clips`). For the small model see [Wan 2.2 TI2V-5B](topic:wan-2-2-ti2v-5b).

## Sources

Two sources work.

**Comfy-Org's split files** from `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` (`split_files/`):

- `wan2.2_{t2v|i2v}_{high|low}_noise_14B_fp16` (28.6 GB each) or `_fp8_scaled` (14.3 GB each)
- the Wan 2.1 VAE (`wan_2.1_vae`, 254 MB; NOT the 5B's VAE)
- UMT5-XXL as for the 5B

**The diffusers repos** `Wan-AI/Wan2.2-T2V-A14B-Diffusers` / `Wan-AI/Wan2.2-I2V-A14B-Diffusers` (`model_source: hf`; `transformer/` = high, `transformer_2/` = low). The diffusers experts are fp32 on disk, about 57 GB each (a bf16 single file is about 28.6 GB).

Under Single files, **High-noise expert file** ([transformer_file](setting:transformer_file)) holds the high-noise expert and **Low-noise expert file** ([transformer_file_2](setting:transformer_file_2)) holds the low-noise expert. In files mode give both expert files or neither. Both are needed, since the untrained expert still renders its half of every sample.

## Memory

Only one expert sits on the GPU at a time while the other waits in system RAM. Estimates per expert on the GPU (not yet measured): bf16 28.6 GB, int8 14.3 GB, nvfp4 8.0 GB. `transformer_quant: auto` ([transformer_quant](setting:transformer_quant)) picks bf16 from 40 GB, int8 from 20 GB, else nvfp4. A pair at int8 needs about 15 GB of free system RAM besides GPU memory.

## Experts to train

**Experts to train** ([wan_experts](setting:wan_experts)) defaults to `both`: it trains a LoRA for each expert, alternating every **Switch experts every** ([expert_switch_every](setting:expert_switch_every)) optimizer steps (default 10), so each expert gets about half the run's steps. `high` or `low` trains one expert alone.

Noise levels are drawn evenly inside each expert's range (ai-toolkit's method). **Timestep sampling, shift and the sigma bounds are ignored** (the run logs it).

The recommended optimizer ([optimizer](setting:optimizer)) is `adamw8bit` (ai-toolkit's documented choice). Keel and Automagic 4 are allowed: they keep a separate sensitivity reference per expert, and each expert's first step only measures. Their effect on likeness is still unmeasured.

## Clips and starting points

- Clips are 4k + 1 frames at 16 fps, sizes multiples of 16.
- For I2V, each clip's first frame is its start picture, and stills train with themselves as the start picture.
- **Sample start pictures** ([sample_start_images](setting:sample_start_images)) sets a start picture per sample prompt. Empty uses the first frames of the first 3 training clips or pictures.
- Suggested starting points (not set automatically): rank 32, alpha 32, lr 1e-4, 512 px, samples 832x480 with 33 frames.

## Samples

With **Turbo LoRA** on auto, samples use the `lightx2v/Wan2.2-Lightning` LoRA pair (Apache-2.0, 1.23 GB each; [turbo_lora](setting:turbo_lora) high, [turbo_lora_2](setting:turbo_lora_2) low): 4 steps, CFG 1, shift 5, samples only.

Off: 40 steps. T2V shift 12, CFG 4 (high) / 3 (low). I2V shift 5, CFG 3.5 / 3.5. See [Turbo LoRA](topic:turbo-lora).

## Saved LoRAs

Saved LoRAs are written as `<name>_high_noise.safetensors` and `<name>_low_noise.safetensors` in ComfyUI format (a one-expert run saves only its file). Load each into its own expert model in ComfyUI's Wan 2.2 workflows.

## Not available for Wan 2.2 A14B

- block swap, compile, kept blocks, model split, data parallel, races, remote render, async probes, EMA, fine-tune
- region weights / watch / steer / sweeps, held-out photos, identity loss and alignment, attention localization, training maps
- Keel face gain, `keel_fb` / `keel3_fb` / Hull, LoRA Isolation, block audit, activation offload, self-training
- region and identity features, reward steps, text-embedder training
- not yet for A14B LoRAs: Test LoRAs, Seed soup, Post-hoc EMA and Probe noise check

## Resume

Resume checks each expert's content fingerprint. A saved state moves between this PC and vast.ai, but a different expert file is refused, even with `resume_force` ([resume_force](setting:resume_force)).
