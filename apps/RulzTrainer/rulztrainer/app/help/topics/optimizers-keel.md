---
id: optimizers-keel
title: Keel optimizers
group: Train
families:
- all
settings:
- keel_gauge
- keel_gauge_eps
- keel_cautious
- keel_pair_sigma
- keel_bands
- keel_band_weights
- keel_consensus
- keel_consensus_power
- keel_consensus_mode
- keel_history
- keel_lookahead
- keel_lookahead_pullback
- keel_lookahead_lr
- keel_lookahead_lr_to
- keel_lookahead_lock
- keel_lookahead_grace
- keel_lookahead_holdout
- keel_lookahead_holdout_band
- keel_lookahead_switch1
- keel_lookahead_switch1_lr
- keel_lookahead_stage1_min
- keel_lookahead_stage1_max
- keel_lookahead_switch2
- keel_lookahead_switch2_lr
- keel_lookahead_stage2_min
- keel_lookahead_stage2_max
- keel_lookahead_step_up
- keel_face_gain
- keel_face_gain_max
- keel_face_gain_beta
- keel_body_weight
replaces:
- Optimizers
dropped:
- item: Setting keys the pack attached to this section that are only named in passing (face_weight, body_weight, lora_targets, isolation_pair_weight)
  reason: kept only as mentions of the probes' face and body weights
summary: 'Keel is Automagic with extra machinery for character LoRAs: gauge preconditioner, noise bands, consensus gate, lookahead and face gain. None of it is proven better than adamw8bit yet.'
---
`keel5` is Keel on [Automagic 5](topic:optimizers-automagic) for character LoRAs: Automagic 5's step and rate, plus the extras below (details in `docs/keel-optimizer.md`). Use it for a person's likeness and race it against `adamw8bit`. It has trained real LoRAs, but no race has compared its likeness with another optimizer's yet. The first Keel, on Automagic 4, was measured on one set with two seeds against `adamw8bit`: it showed a repeated face gain (about 5 to 9 FaceNet points) and no repeated body gain. RulZ AI Trainer removed it with Automagic 4 in 4.159.0; a config naming `keel` or `keel_fb` loads as `keel5` or `keel5_fb`.

## The family

- `keel5`: Automagic 5 plus the machinery below.
- `keel5_fb`: Keel for the face and the body alike, for a LoRA that should hold the build as firmly as the face. See below.
- `keel3` and `keel3_fb`: the same on Automagic 3's step and learning-rate controller instead of Automagic 5's. The rate follows Automagic 3's extremes-only vote on the update signs.

None of the four has been raced yet: race them against `adamw8bit` before relying on them.

Min lr, Max lr, the reset and the **Late taper**, which lets the rate fall over the last part of the run, are on the page of [Automagic 3 and Automagic 5](topic:optimizers-automagic) and work the same here.

On Automagic 5 two of the extras do less: it divides each tensor's gradient by its own size first, so the noise bands' scaling only matters between the micro-batches of one step, and its step is not sign-preserving, so since 4.160.0 the cautious mask also runs on Automagic 5's final step: no element steps against its gradient. The band weights, the consensus gate, the lookahead and the face gain act as on Automagic 3; a lookahead pull also shrinks Automagic 5's record of recent moves with it.

LoKr, OFT and BOFT have no LoRA pairs, so there the gauge preconditioner has nothing to do. The same holds for LoHa, GLoRA and HRA. In a combined adapter, the LoRA part gets the pair rules.

## Gauge preconditioner and cautious mask

**Gauge preconditioner** (`keel_gauge`, on) scales each LoRA pair's gradient by the other factor's r x r Gram (Riemannian preconditioned LoRA). The update then does not depend on how the delta is split between `lora_down` and `lora_up`, and neither factor takes it all.

**Gauge eps** (`keel_gauge_eps`, 0.01) is its floor, as a fraction of the larger Gram's mean diagonal. The still-small factor (`lora_up` starts at zero) is scaled by about the identity until it has grown. Raise it if the kept share that the cautious mask logs falls well under 1.

**Cautious mask** (`keel_cautious`, on) zeroes a preconditioned gradient element that points against the raw gradient (Cautious Optimizers, ICLR 2026), so the step never climbs the loss along a weight. The kept share is logged every 250 steps.

## Noise bands

**Paired sigma** (`keel_pair_sigma`, on) gives all micro-batches of a step (and the DOP pass) one noise level, so the step's gradient sits in one noise band. Bands need it, and it makes the micro-batches comparable.

**Noise bands** (`keel_bands`, default 8, range 1 to 64; 1 = off) splits the noise level (logit sigma -4 to 4) into this many bands. Each weight tensor keeps the gradient power it sees per band, so a step's gradient enters at the tensor's overall scale whatever its band. The quiet bands, where the face forms, take steps as large as the loud ones. Needs paired sigma or one micro-batch per step.

**Band weights** (`keel_band_weights`, empty) then emphasise bands on purpose, as a multiplier on the step's update per band:

- empty: 1 everywhere.
- `identity`: a hump over the face bands, sigma 0.12 to 0.5.
- `subject`: a plateau over the face's and the body's bands alike, sigma 0.18 to 0.82. For `keel5_fb` and `keel3_fb`.
- or one number per band, comma-separated.

## Consensus gate

**Consensus gate** (`keel_consensus`, default 0.5; 0 = off, 1 = only unanimous elements move) scales each weight's update by how many of the step's gradients agree on its sign. What every photo shares (the face) moves; what varies (outfit, background, light) moves less. It needs gradient accumulation of 2 or more.

**Consensus power** (`keel_consensus_power`, default 2.0, range 0.1 to 8) is the exponent on the agreement share. Higher is stricter on partial agreement: at 2, a 3-of-4 split counts as 0.25 agreement before the floor.

**Consensus vote** (`keel_consensus_mode`, default `auto`):

- `sign`: one vote per micro-batch. Stores 1 byte per weight for the step.
- `magnitude`: votes weighted by gradient size, so a photo that says little about a weight barely votes. Stores 4 bytes per weight for the step.
- `auto`: sign for `keel5` and `keel3`, magnitude for the `_fb` names.

## History gate

**History gate** (`keel_history`, default 0 = off, range 0 to 1, `keel5` and `keel5_fb` only) asks the consensus gate's question over time, so it also works at gradient accumulation 1. A weight that has kept moving the same way over the last 64 or so photos takes its full step; one that flips from photo to photo takes a smaller one, never less than 1 minus this value. At 0.5, a weight that only follows noise steps at a little over half size.

It starts after 64 steps and reaches full strength at step 128, so short runs hardly see it. It costs no memory, and the log writes its mean every 250 steps.

Try 0.5 in a race before relying on it. In two small synthetic tests it learned a little slower at first, ended level or very slightly worse, and did not reduce memorising: the self-tuned rate rose to make up for the smaller steps. It has not been measured on photos.

## Lookahead

**Lookahead** (`keel_lookahead`, off) needs likeness probes with face references. The weights that score a new best likeness become an anchor. After the grace probes without a gain, the weights are pulled part of the way back toward the anchor and the learning rate is cut.

- **Grace probes** (`keel_lookahead_grace`, 2, range 0 to 20): probes without a gain before a pull. The count starts over after a pull or an accept.
- **Pull-back** (`keel_lookahead_pullback`, 0.5, range 0.05 to 1): how far a pull moves the weights toward the anchor (1 = all the way).
- **Pull lr factor** (`keel_lookahead_lr`, 0.7, range 0.1 to 1): the learning-rate multiplier at each pull, within the Automagic limits.
- **Pull to lr** (`keel_lookahead_lr_to`, 0): sets the rate to this value at each pull instead of multiplying. 0 uses the factor. Can be below the start rate; below Min lr lands on Min lr; must be below Max lr.
- **Pull lowers Max lr** (`keel_lookahead_lock`, off): after a pull, Max lr becomes the pulled rate for the rest of the run, so the rate can only drop or hold: start high, then finish low once likeness stops improving. Kept across a resume.
- **Use held-out photos** (`keel_lookahead_holdout`, off): the lookahead follows the held-out photos' subject score from the region sweeps instead of the likeness probes. Needs **Hold out N photos** (`holdout_images` above 0) and the region sweeps; it is refused with a race, and on LTX-2 and Wan 2.2 A14B. Grace probes then count held-out sweeps. The sweeps read four noise levels (0.25, 0.5, 0.75 and 0.9; the first three are drawn exactly as before), so the held-out best, `holdout_patience` and `region_steer_holdout` read a mean over four levels: their scores are not comparable with runs on three. Turn on **Pull lowers Max lr** so the rate cannot climb back after a pull. With Resolution step-up it needs **Step up on the held-out photos** (`step_up_holdout`).
- **Held-out gain to count (points)** (`keel_lookahead_holdout_band`, 0.5): with Use held-out photos, how far the held-out subject score must rise, in percent points, to count as a gain (a new anchor) and as still rising (no pull). 0 counts any rise, so the lookahead pulls back only when the score did not go up; between 0 and 10. The held-out stop and best file keep their own 0.5.
- **After 1st pull: timesteps** (`keel_lookahead_switch1`, none) and **1st switch lr** (`keel_lookahead_switch1_lr`, 0): at the first pull the timestep sampling changes to this type (logit_normal, sigmoid, uniform, identity, content, style, logsnr or reference), and the rate is set to the switch lr (0 keeps the normal pull setting; below Min lr lands on Min lr; must be below Max lr).
- **1st type: min steps** (`keel_lookahead_stage1_min`, 0) and **1st type: max steps** (`keel_lookahead_stage1_max`, 0): limits on the starting timestep type, counted from its first step (0 = no limit). Before the minimum nothing is pulled: a pull that is due waits, and the first check after the minimum that is still a miss (and not rising) pulls at once. At the maximum the first switch happens even while the score improves: the weights are pulled back toward the anchor as a pull does, then the timesteps change. With no probes or held-out sweeps to follow, the maximum is the only way the type switches (the early stops wait for it). A resume past the maximum switches at its first step.
- **After 2nd pull: timesteps** (`keel_lookahead_switch2`, none) and **2nd switch lr** (`keel_lookahead_switch2_lr`, 0): the same at the second pull; needs the first switch. Later pulls work as they do without switches. Example: style, then logit_normal, then identity, with a falling learning rate.
- **2nd type: min steps** (`keel_lookahead_stage2_min`, 0) and **2nd type: max steps** (`keel_lookahead_stage2_max`, 0): the same limits on the type after the first switch, counted from the step it began. The last type has no limits. Limits are ignored (never refused) unless the lookahead acts and the type's switch is set; a negative value, or a minimum above its maximum, is refused when they act.
- **Step up resolution at each pull** (`keel_lookahead_step_up`, off): each pull also moves training to the next resolution of Resolution step-up, together with that pull's timestep switch if it has one (a pull at a type's maximum steps too). The pulls then decide the step-ups: Resolution step-up's own count of probes without improvement before the next resolution is not used, unless the lookahead has no likeness probes to follow. A pull at the highest resolution changes nothing more, and the stop at the highest resolution still applies. The log names each one ("Lookahead pull 2: timestep sampling style -> logit_normal, resolution 0.5 -> 1 MP (stage 3 of 3)"), and a resume from a training state keeps the resolution. Acts only with Lookahead and Resolution step-up on (otherwise ignored, and the log says so); refused with Use held-out photos, and with Step up on the held-out photos.

The switches act only with a Keel optimizer and Lookahead on; otherwise they are ignored. They are refused with a race, a fine-tune and `clean_share`, and on MiniMax-H3-Image and Wan 2.2 A14B. The early stops (likeness patience, step-up stop and held-out patience) wait until the last type is reached, then count from zero. A switch is not undone by a later pull. Only a resume from a training state keeps the stage: a new run started from a LoRA file begins at the first type. On SDXL and LTX a switch target means exactly what it names (logit_normal does not become the family's reference curve). If the held-out sweeps stop working, the lookahead falls back to the probes and says so in the log. Monitor and the run report show the type in use, and since which step. At each switch, after the pull, a LoRA is saved as `<job>_switch1_<type that finished>_<step>.safetensors` (`switch2` for the second): the weights after the pull, the weight average when that is on, so a new run started from it starts from the average. A failed save is a warning and training goes on; Keep checkpoints and trimming never delete these files. The run report names why a type changed ("after its step limit" when the maximum ended it).

## Face gain and the _fb names

**Face gain** (`keel_face_gain`, default 0 = off; try 0.5) scales each LoRA pair's step by how much of its gradient comes from the face's tokens, against the median pair. The weights that serve the face move more and the background's less. It needs region maps with faces.

- **Face gain limit** (`keel_face_gain_max`, 2.0, range 1 to 10): the gain stays within 1 / limit and the limit.
- **Face gain EMA** (`keel_face_gain_beta`, 0.9, range 0 to 0.99): how much of the previous gain each step keeps. At 0.9, one batch without a face barely moves it.

In `keel5_fb` and `keel3_fb`, the token gain measures the body's tokens too: the person outside the face box, from the person masks. **Body weight** (`keel_body_weight`, default 1.0, range 0 to 4; 0 = face only) sets their weight against the face's, each region against its own median pair. The consensus gate votes by magnitude, because under the sign vote a face crop's tiny, random-signed gradient for a body-serving weight counts as a full vote against it. The `subject` band weights are its plateau over the face's and the body's noise levels.

The gain is off by default in both, so with the defaults `keel5_fb` differs from `keel5` by the vote alone. Set Face gain (0.5 or 1) to bring the body share in. Set the probes' face and body weights ([Face weight and Body weight](setting:face_weight), `face_weight` and `body_weight`, 0.7 / 0.3 by default) equal with it, since the lookahead and the best and stop decisions follow their combined score. Race it against `keel5` with gradient accumulation of 2 or more: not measured yet.

## What has been tested

On one small body-only set, 8 seeds (`docs/keel-test-results.md`): one rate for every layer beat `by_type` groups by 4.4 body points. **Max lr** at 1e-3, 5e-4 and 3e-4 tied at 1000 steps, and every run was still rising at the end. Use one rate and plan on more than 1000 steps. Keel climbs to the default 1e-3 by about step 200; keep that default or use 3e-4 for the gentlest setting at the same score.

## Limits

Face gain is 0 only on SDXL, LTX-2.3, LTX-2.5 and Wan 2.2 A14B, with any Keel optimizer: those models have no face-token layout for it. `keel5_fb` and `keel3_fb` are refused there too. See [Optimizers](topic:optimizers).
