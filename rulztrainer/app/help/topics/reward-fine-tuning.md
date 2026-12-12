---
id: reward-fine-tuning
title: Likeness reward fine-tuning (second stage)
group: Train
families:
- all
settings:
- reward_steps
- reward_group
- reward_kl
- reward_lr
- reward_noise
- reward_probe_every
- reward_prompts
- reward_sample_steps
- reward_size
- reward_train_steps
replaces:
- Likeness reward fine-tuning (second stage)
dropped:
- item: 29.0 as the combined score before the stage
  reason: the setting's own tip says 29.0, the experimental results table (seed 1234) says 28.7; the table is kept
- item: '''Likeness probes section, Second stage'' and ''Wizard''s experimental extras'' placement'
  reason: classic layout only
summary: An experimental second stage after the normal steps. The LoRA renders pictures, the probes score their likeness, and the better ones are made more likely. Slow, with no visible gain in the one test.
---
Reward fine-tuning adds a stage after the normal steps. The LoRA renders groups of 4 pictures of new prompts, the probes' scorers rate their likeness, and the better ones are made more likely and the worse ones less (Flow-GRPO). The stage is held near the first stage's LoRA.

It aims straight at likeness, but it is slow and can learn what the scorer likes more than what you see. Keep the probes on and look at the pictures.

## Turn it on

**Reward steps** (`reward_steps`, default 0 = off; try 100 to 200) is the number of steps of the stage.

- `<job>.safetensors` stays the first stage's. The stage saves `<job>_reward.safetensors`.
- Steps 0 with a LoRA in **Resume from** runs the stage alone.
- The probes also score the stage's final LoRA when it ends, so its likeness shows next to the first stage's.
- Not available on LTX-2.3, LTX-2.5 or Wan 2.2 A14B. The stage runs on one GPU (with data parallel the other GPUs wait). Not with a full fine-tune, and it cannot follow a race in the same run: run the stage separately on the winner's file.

## Settings of the stage

- **Learning rate** (`reward_lr`, 2e-5).
- **Images per step** (`reward_group`, 4, up to 16): pictures of one prompt per step. Only the differences between them count, so use 4 or more.
- **KL penalty** (`reward_kl`, 0.04): keeps each step's moves near the first stage's LoRA. Higher is safer and slower.
- **Sampler noise** (`reward_noise`, 0.7): the stochastic sampler's noise. Pictures vary more above it.
- **Trained denoising steps** (`reward_train_steps`, 4): of each picture's denoising steps, how many the update trains on.
- **Denoising steps** (`reward_sample_steps`, 0 = the probe steps) and **Size** (`reward_size`, 0 = the probe size, in steps of 64): how each reward picture is rendered.
- **Reward prompts** (`reward_prompts`, one per line): empty builds varied close-up, upper-body and full-body prompts from the trigger word.

## Watching the stage

**Probe every (reward steps)** (`reward_probe_every`, default 0 = use *Probe every*; 1 = after each step, even with *Probe every* 0) gives the stage its own probe cadence. It needs face or body references. Those probes only watch: they never end the stage.

A baseline probe at the stage's start lets the log (and the classic UI's Monitor) show, after each probe, how many points the likeness has moved since the stage began and how much the pictures changed. The picture change is the mean pixel difference, in % of the 0 to 255 range. The last probe is reused as the baseline when it scored the same weights.

## Scores are capped

Each picture's face and body scores are kept within a range: a score far below a stranger's is raised to a floor, and one far above the references is capped. So a body that differs from your body references only in clothing (a coat against unclothed references) swamps the face less. Use reward prompts like your body references, or Body weight 0, to let the body count.

## What was measured

One seed of one small Krea 2 set: 150 steps went from 28.7 to 27.9 combined (seed 1234, from the experimental results table), with one probe after the stage. That is no visible gain. A step took about 80 to 100 s on a 48 GB card (3.5 hours for the stage) and about 77 s on a 16 GB card with nvfp4. The probes keep the best checkpoint and the first stage's LoRA is kept.

Because the probes' ArcFace is the same recognizer the stage trains against, judge the run with the [Gold face scorer](topic:gold-face-scorer): the reward stage logs a warning when ArcFace runs more than 10 points further ahead than when the stage began. See also [Likeness probes](topic:likeness-probes).
