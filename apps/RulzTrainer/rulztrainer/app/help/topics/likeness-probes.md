---
id: likeness-probes
title: Likeness probes
group: Train
families:
- all
settings:
- probe_every
- probe_seeds
- probe_floor_seeds
- probe_at_start
- probe_size
- probe_steps
- probe_cfg
- probe_seed
- probe_ema
- face_refs
- body_refs
- face_weight
- body_weight
- likeness_normalize
- likeness_noise_band
- likeness_track_best
- likeness_patience
- likeness_per_person
- face_gold
- copy_check
replaces: []
dropped: []
summary: Likeness probes render a few pictures during training and score how much they look like the person. This page is the overview; it links to the pages on noise, the gold scorer, copies and prompts.
---
A likeness probe renders a few pictures every so often during training and scores how much they look like your references. The scores pick the best checkpoint, stop a run early, steer races and more. Use probes whenever you train a person.

## What a probe needs

- **Face reference images or folders** (`face_refs`) and/or **Body reference images or folders** (`body_refs`), one path per line. A face probe needs face references and a body probe needs body references; a body-only probe needs no face references.
- A face probe prompt and a body probe prompt: [Probe prompt presets](topic:probe-prompt-presets). Empty means no probe of that kind.
- **Probe every N** (`probe_every`, default 0 = off), in steps or epochs: the choice beside it (`probe_every_unit`). It also probes once at the last step, so the final LoRA has its own score.
- The scoring models, downloaded the first time they are needed. If one cannot be loaded, training goes on without those scores and the Monitor shows a warning at the top. To get the scores, stop the run and start it again: it tries the download again.

## The score

- Face and body scores go into one combined score: **Face weight** (`face_weight`, 0.7) and **Body weight** (`body_weight`, 0.3).
- **Normalize face and body scores** (`likeness_normalize`, on) puts them on one scale: 0 is a stranger, 100 is your references. The step-0 probe of the base model is the zero. **Probe at step 0** (`probe_at_start`, on) takes it, with **Step-0 seeds** (`probe_floor_seeds`, 4) renders for a steadier zero.
- **Score smoothing (EMA)** (`probe_ema`, 0.5) is the weight on the previous value.
- **Likeness per person** (`likeness_per_person`, `auto`): with several people under Isolation, each is scored against their own references, prompts and scale, and the run follows the weakest person.

## How a probe renders

**Probe size** (`probe_size`): the face probe is size x size; the body probe is a 2:3 portrait with the same pixel count (1024 gives 832 x 1248). **Probe steps** (`probe_steps`), **Probe CFG** (`probe_cfg`), **Probe seed** (`probe_seed`, 1234, the first seed) and **Seeds per probe** (`probe_seeds`, 1; the scores are averaged).

A new setup uses the Fizgig [preview recipe](setting:preview_recipe): the probes render with the samples' model, LoRAs, steps and CFG at Fizgig's preview size (1024 px for most models; 768 px for FLUX.2 Klein 9B and MiniMax H3; 2048 px for MiniMax-H3-Image). The Classic recipe, which a setup saved before 5.32 keeps, renders them at 512 px in 8 steps at CFG 1 unless set otherwise. Probe scores made under different recipes are not comparable.

## What the scores do

- **Keep best checkpoint** (`likeness_track_best`, on) saves `<job>_best.safetensors` whenever the smoothed combined score beats its best by more than the **Noise band** (`likeness_noise_band`, 1.0 point).
- **Early stop** (`likeness_patience`, 0 = never) stops after that many probes without improvement. It is not used while Resolution step-up is on.
- Races, the learning-rate control, the curriculum and Keel's lookahead follow the scores too.

## Keeping the scores honest

- Part of every score is the seeds' luck: [Probe noise check](topic:probe-noise-check).
- Training against the probes' own ArcFace can raise its score without a better face: [Gold face scorer](topic:gold-face-scorer).
- A LoRA can redraw a training photo: [Copy check](topic:copy-check) and [Near-duplicate photos](topic:near-duplicate-photos).
- An overtrained LoRA can drift off its prompt's framing: [the prompt check](topic:probe-prompt-presets).
- Probes can render on an idle GPU: [Probes on the second GPU](topic:probes-second-gpu).
- Training maps show where the LoRA learns: [Training maps](topic:training-maps).
- A second stage that trains on the scores: [Reward fine-tuning](topic:reward-fine-tuning).
