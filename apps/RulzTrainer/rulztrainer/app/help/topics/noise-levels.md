---
id: noise-levels
title: Noise levels and loss
group: Train
families:
- all
settings:
- timestep_sampling
- timestep_shift
- resolution_shift
- sigma_min
- sigma_max
- logit_mean
- logit_std
- sigmoid_scale
- content_power
- logsnr_mean
- logsnr_std
- timestep_buckets
- high_noise_downscale
- high_noise_sigma
- high_noise_from
- clean_share
- loss_type
- loss_weighting
- signal_correction_noise
replaces: []
dropped:
- item: Wan 2.2 A14B note (noise levels drawn per expert; timestep sampling, shift and sigma bounds ignored) and the MiniMax-H3-Image reference note
  reason: they belong to those family pages
summary: Which noise levels the training steps practise on and how the loss weighs them. The defaults are right for most runs; the other choices are for racing.
---
Each training step adds noise to a picture at a noise level (sigma, from 0 for a clean picture to 1 for pure noise) and asks the model to undo it. These settings choose which levels are drawn and how the error is weighted. Leave the defaults unless you are racing a change.

## Timestep sampling

**Timestep sampling** (`timestep_sampling`, default `logit_normal`) is how noise levels are drawn:

- `logit_normal`: a bell curve that favours the middle levels, set by **Logit mean** (`logit_mean`, 0) and **Logit std** (`logit_std`, 1).
- `sigmoid`: the same with a single scale, **Sigmoid scale** (`sigmoid_scale`, 1).
- `uniform`: every level equally.
- `identity`: a bell centred on low noise, where detail is. The Guided path describes a median of about 0.38.
- `content`: toward low noise. `style`: toward high. **Content power** (`content_power`, 3) bends the draw: sigma = u^p for content, 1 - u^p for style.
- `logsnr`: mostly very noisy steps, for style LoRAs. **Log-SNR mean** (`logsnr_mean`, -6) and **Log-SNR std** (`logsnr_std`, 2); the paper recommends -6 and 2 or 3.
- `reference`: the model family's own recipe.

Tested on one small Krea 2 set: `identity` and `content` tied plain `logit_normal` (identity 33.2 combined on one seed; content 34.9 and 27.3 on two seeds, a slow start and a late climb that did not repeat).

## Shift and range

- **Timestep shift** (`timestep_shift`, default 1) shifts the drawn noise levels. 1 leaves them as they are.
- **Resolution shift** (`resolution_shift`, off) shifts the levels by the picture's size, the way the model's own sampler does: the larger the picture, the more steps go to high noise (about x1.8 at 512 px, x2 to x3 at 1024 px, by model). It works with every mode except `reference`, whose curve already carries the shift, on top of Timestep shift. Community reports say 1024 px barely learns without a higher shift. Ignored by SDXL and MiniMax-H3-Image.
- **Sigma min** (`sigma_min`, 0) and **Sigma max** (`sigma_max`, 1): the lowest and highest noise level trained on. The drawn levels are rescaled into this range.

## Even coverage and the clean end

- **Timestep buckets** (`timestep_buckets`, default 0 = off; experimental) cuts the sampling curve into this many equal slices and makes every that many draws take one from each, so a short run or a small dataset covers the curve evenly. 2 and more; 10 to 20 is a usual start (musubi-tuner's `num_timestep_buckets`). Not with `reference`. Lost on one small Krea 2 set: 16 buckets read 26.8 combined, unexplained and not repeated.
- **Smaller latents on high-noise steps** (`high_noise_downscale`, default 0 = off, 0.5 to 0.95; experimental, untested here on a GPU) follows arXiv 2608.04448: above `high_noise_sigma` (default 0.5) the fine detail is buried in the noise, so a batch whose sigmas are all above it trains on a second cached latent of each picture, its bucket's edges times this, after the first `high_noise_from` share of the steps (default 0.25). The sigma draw, the loss and the optimizer are unchanged. The paper's numbers, not measured here: 1024 to 896 (0.875) at sigma above 0.5 from 25% of the steps cut training time by 14.6% with the LoRA close to a full-size run, on Anima LoRAs only. It costs a second latent cache per picture (more caching time and disk). Batches that use face or identity losses, id or body alignment, attention localization, background_kept, element boost, LoRA Isolation pairs or DOP, edit references, clips or sound train at full size. The share is of the planned steps: a run planned at 50000 steps and stopped at 4000 never reaches it. The log says when they start and why a batch stayed at full size. The sigma and the full-size share show once the downscale is above 0.
- **Clean-end share** (`clean_share`, empty = the sampler's own; experimental) is the share of training steps at the clean end (noise below half), where faces and fine detail are refined. For MiniMax-H3-Image it is the share at the model's last fixed noise level, and it changes how often the fixed levels are drawn, not the levels. 40 means 40% all run. `75:5:40` means 75% for 5 epochs, then 40%. Commas give each epoch its own share, the last held. A full fine-tune counts rotations, not epochs. Fizgig's MOSS schedule `60:7:30:8:3` was the best of eight on MOSS-Image; with Muon it uses `11:7:40:8:3`, not measured here. On Krea 2 here `60:7:30:8:3` tied plain.

## Loss

- **Loss weighting** (`loss_weighting`, default `none`): `min_snr` or `sigma_sqrt` weight the loss by noise level. SDXL does not take `sigma_sqrt`.
- **Loss type** (`loss_type`, default `mse`; experimental): `band` (from AI-Toolkit) splits each error into fine-to-coarse detail bands and drops the bands the noise has buried at that step. Near no noise it is the same as `mse`. Its loss value runs lower than `mse`, most at high noise: compare runs by samples and probes, not by the loss. It scored poorly at 1e-4 on one small Krea 2 set (19.0 combined), still rising at step 2000. SDXL uses `mse` only.
- **Signal correction noise** (`signal_correction_noise`, default 0 = off, range 0 to 1; experimental) mixes a little of the inverted picture into the training noise, so the model learns to push harder toward the picture. It fades to none at pure noise. From AI-Toolkit, where the default is 0.1. Too high can oversaturate or make training unstable. Not yet measured here, so race 0 against 0.1. Compare by samples and probes, not by the loss, because the target changes too. Not for Ostris MGIT, which trains without noise.

See also [Sampling model](topic:sampling-model) and [Configuration race](topic:configuration-race), where you can race two noise settings.
