---
id: optimizers-automagic
title: Automagic 3 and Automagic 4
group: Train
families:
- all
settings:
- automagic_groups
- automagic_polarity_history
- automagic_sensitivity_quantile
- automagic_vote
- automagic_max_lr_change
- automagic_min_lr
- automagic_max_lr
- automagic_lr_reset
- automagic_lr_reset_to
- automagic_clip_threshold
- automagic_compile_slabs
replaces:
- Optimizers
dropped:
- item: 10x
  reason: Automagic 3's step speed against Automagic 4's; the manual and the Guided text disagree, so only 'slower' is kept
- item: Relative step speed of Automagic 3 against Automagic 4
  reason: the manual says about 10x slower, the Guided text says 2.2 s against 1.6 s a step; only 'slower' is kept
summary: Automagic 3 and 4 tune the learning rate themselves from the direction of each weight's updates. This page lists their settings and what is known about them.
---
`automagic3` and `automagic4` tune the learning rate themselves from the directions of the weights' updates. The rate you set is only the start. Use them when you do not want to hunt for a learning rate. Their speed and learning rates were measured; whether they reach likeness first is not, so race them against `adamw8bit`.

## What does not apply

The learning-rate schedule, warm-up, LoRA+ and the per-image rate do not apply to the Automagic family.

## Automagic 4

Automagic 4 differs from Automagic 3 in two ways:

- It takes a smaller step for the most sensitive weights (**Sensitivity quantile**).
- Its rate holds on a noisy loss instead of drifting up. ai-toolkit's v4 raised the rate 1.6% a step on gradient noise (doubling every 44 to 100 steps) until the LoRA turned to noise. This port fixes that with a graded **Vote** and a **Max lr change** of 5% a step.

On a real Krea 2 LoRA, upstream's rate ran from 1e-4 into its 1e-3 ceiling by step 100 and stayed there. This port's peaked at 6e-4 and eased back to 3e-4 by step 160.

On a rank-16 LoRA its step is as fast as adamw8bit's. It is about 3x slower at rank 64 and 6x on a full fine-tune. Its state is 1 byte per weight at the default polarity history of 8.

## Automagic 3

Automagic 3 is the version ostris advises where Automagic 4 is unstable. Its rate follows an extremes-only vote: only unanimous sign windows vote up and perfectly alternating ones vote down. It has no cap on the most sensitive weights and no Vote, Sensitivity quantile or Max lr change setting. Its step is slower.

## Settings

**Automagic lr groups** (`automagic_groups`, default `single`): `single` gives every layer one learning rate. `by_type` gives text-side layers (Krea's text fusion), attention, feed-forward and the rest each their own rate, so a small, slower group is not outvoted by the large ones. Fizgig trains Krea 2 this way, with a polarity history of 16. With [Keel](topic:optimizers-keel), use one rate: it beat `by_type` by 4.4 body points over 8 seeds on one body-only set (p = 0.03).

**Polarity history** (`automagic_polarity_history`, default 8, range 2 to 64): how many steps of update signs the optimizer remembers.

**Sensitivity quantile** (`automagic_sensitivity_quantile`, default 0.9, Automagic 4 only): weights whose gradient power is above this share of the LoRA's elements take a smaller, Newton-like step. At 0.9 that is the top 10%: on Krea 2, the attention values and keys of the early blocks and the timestep path.

**Vote** (`automagic_vote`, default `graded`, Automagic 4 only): `graded` uses the mean update sign squared minus the sign-flip rate. It is zero on noise, up on a trend and down on overshoot, so it holds the rate on a noisy diffusion loss, climbs while there is signal and anneals after. `extremes` is Automagic 3's rule.

**Max lr change / step** (`automagic_max_lr_change`, default 0.05): the most the rate may move in one step (0.05 is about 5%). The signs that judge a step arrive only over the next polarity-history steps, so this bounds how far the rate can overshoot meanwhile.

**Min lr** (`automagic_min_lr`, default 2e-5) and **Max lr** (`automagic_max_lr`, default 1e-3) are the floor and ceiling of the self-tuned rate. A floor not below the learning rate drops to a fifth of the learning rate. Before 3.24.0 the floor was 1e-8; the community saw the rate sink to 1e-5 and below and learning stop.

**Reset lr at Max lr** (`automagic_lr_reset`, off) and **Reset to** (`automagic_lr_reset_to`, 0 = the start rate): each time the rate reaches Max lr it drops back and the run goes on. Not measured yet.

**Clip threshold** (`automagic_clip_threshold`, default 1.0): how large an update may be before it is trimmed (the update trust region).

**Compiled fine-tune update** (`automagic_compile_slabs`, off): for fine-tunes with Automagic 4 or Keel. It runs the large-weight update through torch.compile, about twice as fast on that part (-49 to -53% measured on an RTX 5090). Cost: a few seconds of compiling at the start and about 90 MB more GPU memory. Same results. Needs Triton (Linux); without Triton or a GPU it runs as before. No effect on a LoRA.
