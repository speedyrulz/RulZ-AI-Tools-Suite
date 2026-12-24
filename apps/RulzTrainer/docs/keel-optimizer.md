# Keel: an identity-first optimizer for character LoRAs (design)

> **Since 4.159.0** this design describes the first Keel, built on Automagic 4. RulZ AI Trainer removed Automagic 4
> and that Keel (`keel`, `keel_fb`) in 4.159.0; the same mechanisms now run as `keel5` / `keel5_fb` on Automagic 5
> (`rulztrainer/optimizers/automagic5.py`) and as `keel3` / `keel3_fb` on Automagic 3. A config naming `keel` or
> `keel_fb` loads as `keel5` or `keel5_fb`.
>
> Keel on Automagic 5 has trained real LoRAs since, but nothing on it has been raced yet.

<details><summary>How to read this text for Automagic 5</summary>

Where the text below names Automagic 4's sensitivity balance, graded vote, row slabs or `Automagic4` hooks, read
Automagic 5:

- It has none of the first three.
- It takes the two gain hooks (`update_gain`, `_element_gain`) the same way.
- It divides each tensor's gradient by its own RMS, so the noise bands matter only between the micro-batches of a step.
- Its rotated step is not sign-preserving, so since 4.160.0 Keel5 runs the cautious mask a second time, on
  Automagic 5's final update direction (`Automagic5._sign_mask`).
- A lookahead pull also shrinks Automagic 5's recent moves by the pull and drops its bf16 rounding remainder.
- Automagic 5's stochastic rounding draws from its own generator (the run's seed), not the global one.

</details>

Status: milestones 1 to 5 built (`rulztrainer/optimizers/keel.py`: E, F, B with paired sigma, A with the accumulation
hook and `gather()`, D with `on_probe`, and C with the LoRA face tap, `optimizer: keel`), plus the face-and-body
version (`optimizer: keel_fb`: the body share in C, the magnitude vote in A, the `subject` band preset in B; the same
class); milestone 6 (the README's Wizard choice after the races, phase 1b / 2) is design.

Working name "Keel" (the part of the boat that keeps it from drifting sideways). Every number below is a starting
value to race, not a measured one. What has been measured is in [keel-test-results.md](keel-test-results.md).

## 1. Goal

A drop-in `optimizer: keel` for RulZ AI Trainer that trains character LoRAs with the highest held-out likeness
(the FaceNet gold face score of the probes) at a given step budget, without raising SSCD copy similarity, and
that keeps the likeness when the LoRA is used on the family's Turbo model, below strength 1, or stacked with a
style LoRA.

Non-goals: a general-purpose optimizer (style LoRAs, full fine-tunes keep Automagic 4 / adamw8bit), fused mode,
anything that changes the saved file (the output stays a plain LoRA / LoKr).

## 2. Why the optimizer, when the loss already knows about identity

Everything identity-shaped in RulZ AI Trainer today acts on the loss, the data or the schedule: region weights,
the identity loss, `id_align`, DOP, the curriculum, self-training. The optimizer gets one summed gradient per
step ([trainer.py, `gather()`](../rulztrainer/trainer.py#L3265)) and cannot tell the face from the background, photo A
from photo B, or sigma 0.2 from sigma 0.9.

That matters because Adam-style optimizers (AdamW, Adafactor, Automagic) divide each weight's step by that weight's
own gradient scale. Scaling the gradient of a weight by a constant therefore barely changes its step: a weight whose
gradient comes mostly from background tokens sees `background_loss_weight: 0.3` shrink its gradient, and the second
moment scales it straight back.

Region weights work only where face and background gradients mix inside one weight. Two design rules follow:

1. **Emphasis goes on the update, after normalisation**, never on the gradient that feeds the moments
   (which is why the cautious mask of ICLR 2026 masks the update, not the gradient).
2. **Anything that must be compared across examples or noise levels has to be seen per micro-batch**, before
   the sum. The optimizer already has a per-backward hook for that
   ([automagic3.py, the hook](../rulztrainer/optimizers/automagic3.py#L236)).

## 3. Shape of the design

`Keel(Automagic4)` in `rulztrainer/optimizers/keel.py`. It keeps Automagic 4's self-tuned learning rate,
factored second moment, bucketed update, 1 byte/weight sign history, state mirrors and the race / relay
behaviour, and adds six mechanisms, each behind its own switch so race rows can test them one at a time.
With every switch off it is Automagic 4 exactly (a test asserts bitwise equality on a fixed problem).

The trainer feeds it context through a small, optional API; without any call it behaves like Automagic 4:

| call | when | what for |
|---|---|---|
| `observe(sigma: Tensor)` | before each micro-batch's backward | the batch's noise band (B, C) |
| `gather()` | after the last backward, before `clip_grad_norm_` | hands the accumulated gradients back as `p.grad` (A, B); `step()` calls it itself if the trainer did not |
| `on_probe(score, band, ema)` | after each likeness probe decision | the lookahead accept / pull-back (D) |
| `face_share(p) = float` | set by the LoRA layer tap during backward | per-tensor face share of the gradient (C) |

Per micro-batch k (all K micro-batches of a step share one sigma band b, see B):

```
g_k           = grad of micro-batch k, per tensor t
rms[t, b]    <- ema(rms[t, b], rms(g_k[t]))                 B  band statistics
acc[t]       += g_k[t] / sqrt(rms[t, b])                    B  every band speaks equally
agree[t]     += sign(g_k[t])            (int8)              A  consensus
face[t]      += energy of g_k[t] from face tokens           C  (LoRA layer tap)
```

Per step:

```
g  = gauge(acc)                                             E  r x r preconditioner, LoRA pairs only
u  = automagic4_update(g)                                   normalise, trust-region clip, sensitivity balance
u *= floor + (1 - floor) * ramp(|agree| / K)                A  emphasis after normalisation
u *= band_weight[b]                                         B
u *= clamp((face[t] / ref) ** gamma, 1 / gmax, gmax)        C  per tensor
u *= mask(u * g > 0) / mean(mask)                           F  cautious
theta -= lr * u ;  lr <- automagic vote (unchanged)
```

At each probe: D.

## 4. The mechanisms

### A. Cross-photo consensus gate

**Idea.** A character LoRA should learn what is true in every photo (the face, the eyes, the hair line, the
build) and not what varies between them (the outfit, the background, the light). Averaging gradients learns
the union; the AND-mask (Parascandolo et al., ICLR 2021) and SAND-mask show that moving a weight only where
the per-example gradients agree in sign suppresses the per-example shortcuts and keeps the shared mechanism.

**Signal (as built).** `gradient_accumulation` K >= 2 at batch size 1 (the wizard's usual character setup).

A post-accumulate-grad hook on every parameter, armed by `zero_grad()` and disarmed by `step()` (so a backward outside
a step, or another optimizer training the same tensors in a sequential race, is left alone), adds `sign(g_k)` into an
int8 `agree` buffer per tensor (a per-step buffer on the optimizer, not state; K <= 127) and accumulates the gradient
itself (fp32 sum in `p._accum_grad`, Automagic's stochastic low-precision sum for a parameter that is not fp32),
setting `p.grad = None` so the next backward produces the next micro-batch's gradient on its own.

Every backward of the step votes (the DOP pass included); K is counted per tensor. `gather()` writes the sum back to
`p.grad`; the step loop calls it before `reduce_grads` and `clip_grad_norm_`, and `step()` does it itself otherwise.
`observe(sigma)` moved into `work()`, right before each backward of the primary model copy (and before the DOP pass),
so the hook knows the micro-batch's band.

**Gate (as built).** `a = |agree| / K` in [0, 1]; `gate = floor + (1 - floor) * a ** power`, with
`floor = 1 - keel_consensus` (consensus 0 = off, 1 = a hard AND-mask) and `power = keel_consensus_power` (2).

Applied to the update after the sensitivity balance, before the sign history is written, so the vote sees the gated
update's magnitude (a gated-off element carries no vote weight, like a dead one): `Automagic4._element_gain`, a hook
on the bucketed and the slab update that Keel fills from `agree`.

K < 2 gives gate 1 (a one-time note); a loop that hands the optimizer the step's sum (the parallel race's
`collect_grads`, a replica reduce) never fires the hook, so the gate is 1 there too (noted once). The mean gate is
logged every 250 steps.

**Magnitude vote (as built, `keel_consensus_mode`).** The sign vote gives every gradient the same say. In a step
mixing a face crop and a full-body photo, the weights that serve the body get from the crop a near-zero gradient of
random sign, which still casts a full vote: with K = 2 half of the body-serving elements sit at the floor on every
such step, while the face-serving elements get agreeing votes from both photos.

The gate is therefore face-biased by construction in mixed batches, and the bias is an artefact of the vote, not a
design choice.

`magnitude` weighs each gradient by its size: the hook also sums `|g_k|` (an fp32 buffer per tensor for the step),
`gather()` turns the two sums into `a = |sum g_k| / sum |g_k|` per element (the same `a` when every gradient has the
same size, nearly 1 where one gradient dwarfs the rest; a sum of exactly 0 reads 0) and the gate is the same function
of it.

A replica's sum joins the sums through `take_replica` before `gather()` (the step loop reduces the replicas first,
then gathers, since this change), so the ratio is exact; a reduce after `gather()` carries the ratio forward to
`|S + g| / (M + |g|)` with `M` recovered as `|S| / a` (exact unless `S` cancelled to exactly 0).

`auto` is `sign` for `keel` and `magnitude` for `keel_fb`; plain Keel keeps the sign vote so the R3 race compares
against what was built. The gain is off by default in both, so with the defaults `keel_fb` differs from `keel` by the
vote alone.

**History gate (as built, `keel_history`, `keel5` / `keel5_fb` only, 4.168.0).** The gate above needs K >= 2. At K = 1
the same question can be asked of time: does this element keep moving one way from photo to photo? Automagic 5 already
stores the answer, `m`, the average of each element's last ~64 unit-RMS moves (decay `d` = 63/64, 1 byte per weight,
what its lr vote reads).

`a = min(1, |m| / (3 sigma_m))`, with `m` this step's (updated first) and
`sigma_m = sqrt((1 - d) / (1 + d) * (1 - d^(2 age)))` the spread of `m` under random unit-RMS moves after `age` steps
(0.089 once full); `gate = (1 - c) + c a^2`, `c = keel_history * clamp(age / 64 - 1, 0, 1)`: nothing for 64 steps, all
of it from 128.

Under pure noise the mean of `a^2` is 0.11, so the gate's mean there is `1 - 0.89 c`, and no element goes under
`1 - c`. It is a step size only, applied after `m` is updated: `m` and the lr vote see the ungated move, or an element
once gated would look quieter still and never come back. A lookahead pull by `b` shrinks `m` by `1 - b`, so `age`
becomes the age at which `m` would have that spread.

It runs in the eager, the batched and the fused step alike (tests compare them), costs no memory, and 0 is bit for bit
the step without it. What two synthetic CPU tests (a shared target plus a part of its own per photo, K = 1, 3 seeds
each, the second with room to memorise) showed: with the gate a run is slightly slower at first and level or very
slightly worse at the end, and it memorises the same amount.

The smaller steps make the lr controller raise the rate, which gives most of the difference back. So it is off by
default, and a race on photos decides.

**Paired sigma.** Sign disagreement between micro-batches at different noise levels is mostly the noise
level, not the content. With `keel_pair_sigma` the step draws one sigma per step
([`sample_sigmas`](../rulztrainer/trainer.py#L559) once instead of per batch) and every micro-batch uses it.
Noise cannot be shared (buckets differ in shape); sigma is what matters.

**Multi-GPU (as built).** Replica LoRA parameters are not the optimizer's, so their micro-batches never reach
the hook; [`reduce_grads`](../rulztrainer/multigpu.py#L64) takes a `take(primary_param, replica_grad)` callback
and the step loop passes `Keel.take_replica`: the replica's sum over its micro-batches is scaled by the step's
band (when the step's observations sit in one band, which paired sigma guarantees; `work()` reports a replica's
sigmas with `observe(sigma, hook=False)` so they count toward that check and the band weight) and counted as
one vote, so every GPU's photos vote, a replica's as one.

**Cost.** 1 B/weight (`agree`, for the step; 4 B/weight with the magnitude vote), a few small elementwise kernels
per tensor per gradient in the hook (the sign or the size, its sum, the band's power and scale, the fp32 sum), K >= 2
required (a note and gate 1 otherwise).

**Risks.** The gate also amplifies anything the dataset shares that is not the person (one photographer's
light, a recurring outfit); the floor keeps those learnable, the copy check measures them. A hard AND-mask
(floor 0) on 4 micro-batches keeps only elements where all 4 agree, about 1/8 under pure noise: expect
learning to slow, so the Automagic vote will raise the lr to compensate; watch `automagic_max_lr`.

**Expected measurable effect.** Higher gold score per step, lower SSCD similarity to the training photos
(`copy_check: on` logs it on every probe).

### B. Noise-band normalisation

**Idea.** Gradient scale and variance vary a lot with sigma (Min-SNR; *Addressing Negative Transfer in
Diffusion Models*; adaptive non-uniform timestep sampling). One second moment per weight is set by the
loudest band, usually not the band where the face forms (sigma 0.2-0.5 at 1 MP). EDM2 learns a per-noise-level
weight for the same reason. Doing it in the optimizer makes it per tensor: a timestep embedder and an
attention output get different balances.

**Mechanism (as built).** `keel_bands` (8) equal bands in logit(sigma) over [-4, 4] (sigma 0.018 to 0.982; the ends
take what lies beyond), after the shift. Per tensor: `band_ms` [bands + 1] fp32, a running mean (10 observations, then
an EMA of that window) of the gradient's mean square per band plus the overall one, and `band_n` the observation
counts (an observation is a step that saw the band).

The trainer calls `observe(sigma)` right before every backward of the step (the DOP pass included; `zero_grad()`
starts a new step), and the accumulation hook (A) takes each gradient as it lands: its raw power goes into the step's
per-band sums, it is scaled by `sqrt(ms_all / ms_b)` from the statistics (1 until the band has 8 observations, capped
at 10x; a scale per band precomputed at the end of the previous step), and the scaled gradient enters the fp32 sum, so
it enters the second moment at the tensor's usual scale whatever its band and a step spanning several bands is handled
per micro-batch.

A micro-batch whose images span bands (`batch_size > 1` with paired sigma off) is left alone. A loop that hands the
optimizer the step's sum (the parallel race) is normalised per step in `step()`, and only when the step sits in one
band (logged once otherwise), as M2 built it.

Then `band_weight[b]` (`keel_band_weights`: `""` = 1 everywhere, `identity` = `0.5 + 0.8 exp(-((c + 0.7) / 1.5)^2)` at
each band's logit centre `c`, about 1.3 over sigma 0.12 to 0.5; `subject` = `0.6 + 0.7 exp(-(c / 2.2)^4)`, a plateau
of 1.2 to 1.3 over sigma 0.18 to 0.82 falling to 0.6, since the body's silhouette and proportions are decided at high
noise where the identity hump falls to 0.5; or 8 comma-separated numbers; the mean of the micro-batches' weights when
they differ) multiplies the step's update through `Automagic4.update_gain`, a hook that scales the update after the
vote and before the decay.

Paired sigma is then for the consensus gate. The per-band gradient RMS relative to the overall (mean over tensors) and
the steps seen per band are logged every 250 steps.

**Interplay.** This removes the band imbalance that `loss_weighting` and `clean_share` partly steer with.
`loss_weighting` still changes which band's *content* the gradient carries within a step; its scale effect is
gone, which is the point. `timestep_sampling` keeps deciding how often each band is visited.

**Cost.** Negligible. Needs `observe(sigma)`; without it, one band (= off).

### C. Face-token gain

**Idea.** Weights whose gradient mostly flows through the face's tokens take a larger step; weights serving
the background a smaller one. Unlike the identity loss it cannot be gamed: the gain is a positive scalar on
the diffusion update, so the step still descends the diffusion loss and cannot steer toward features that
fool a face recognizer (the failure the FaceNet gold judge exists to catch).

**Signal (as built).** In [`LoRALinear._added`](../rulztrainer/lora.py#L886) (LoRA kind only) a tensor hook on the
LoRA output `u = h B^T` (`h = x A^T`, kept detached) hands the backward's per-token output gradient `du` to
`_tap_face`, which forms per sample `G = du^T h` ([out, r], `lora_up`'s gradient before the scale) and the face part
`G_face = (du * mask)^T h` over the image tokens, summed over the samples with a face, and reports `||G_face||^2` and
`||G||^2` to `Keel.face_energy(lora_up, ...)`: one extra rank-r product per layer and sample, no second backward, no
sync.

<details><summary>How the face mask reaches the tap</summary>

The trainer arms the tap per micro-batch (`lora.arm_face_tap`) with each sample's mask from the region map's
`face_cells` ([regions.py](../rulztrainer/regions.py#L272)), one token per 16-px cell, row-major
(`lora.face_token_mask`), and the model's token layout from the alignment [`Taps`](../rulztrainer/alignment.py#L48)
(`set_layout`; a bare `Taps()` is installed when no alignment loss needs one).

The image tokens are the layout's when the layer's input holds the whole sequence, all of it when the input is the
image tokens alone (a double-stream block's image side), and a text-only input is skipped. The blocks checkpoint
non-reentrantly, so the main forward's hook is the one that fires and the recompute's never does: a layer is reported
once per backward (a test checks the energies match with and without checkpointing).

The hooks are Python, so `compile_model` is off with the gain on. The primary copy's micro-batches only: a
data-parallel replica's are not tapped (its parameters are not the optimizer's), nor the parallel race's.

</details>

**Gain (as built).** Summed over the step's micro-batches, `share[t] = e_face / e_total` per reported tensor, `gain[t]
= clamp((share[t] / median_share) ** keel_face_gain, 1 / keel_face_gain_max, keel_face_gain_max)`, the median over the
tensors reported with energy this step, EMA'd over `keel_face_gain_beta` (0.9) into `state[p]["face_gain"]` (a 0-dim
fp32; the pair's `lora_down` gets the same; it round-trips with the state and is dropped when the gain is off).

Applied per tensor to the update through `Automagic4._element_gain`, next to the consensus gate (after the balance,
before the sign history). Tensors without a report keep their gain, so a step without a face changes nothing, and
items without a face (`face_cells None`) contribute to neither energy. The gain's min / median / max over the pairs is
logged every 250 steps.

**Body share (as built, `keel_fb`).** The face box alone leaves the build to the background's gain.

With `body_weight` > 0 (`keel_body_weight`, 1; `keel_fb` only, plain `keel` passes 0) the trainer also arms the tap
with each sample's body mask ([`lora.body_token_mask`](../rulztrainer/lora.py): the region map's subject cells, the
prior's complement, minus the face cells, so it needs the person masks, which `wants_person_masks()` requests), the
hook forms the body part `(du * body_mask)^T h` as well, over the samples with a face or a body, and reports a fourth
energy.

The two regions cannot be pooled into one subject mask: the body covers many more tokens than the face and would set
the share by area alone.

Each region's share is normalised by its own median over the reported tensors and the two ratios combine as a weighted
geometric mean, `gain = exp(keel_face_gain (log r_face + body_weight log r_body) / (1 + body_weight))`, clamped as
before; a region that no sample reported this step (its energy 0 in every tensor: person-only photos, or face crops)
is left out of the mean, so each step moves the gain by what it saw. One more masked rank-r product per layer and
sample.

**Cost.** About 5-15 % of step time (one [tokens, r] x [tokens, out] product per LoRA layer, the `h` buffers
of a block; one more with the body share). LoKr / OFT: gain 1.

**Risks.** The share is per tensor, not per element, so it cannot push background-only elements inside a
tensor; a per-element version (factored row/col face energy, like the second moment) is a phase-2 option.
Blocks where every tensor has the same share get gain 1 by construction (median).

### D. Probe-gated lookahead

**Idea.** The probes with the held-out FaceNet judge are the one signal nothing trains on. Lookahead (Zhang
et al. 2019) keeps slow weights and pulls the fast weights toward them; here the probe decides.

**Mechanism (as built).** Keel keeps an anchor copy of every trained tensor in `state[p]["anchor"]` (fp32, on the
parameter's device, with the anchor's score mirrored per tensor as `state[p]["anchor_score"]`; parked, moved and
relayed with the rest of the state).

The trainer's `run_probe` calls `on_probe(score, band, ema)` after the controller's decision, once the raw weights are
back in the LoRA (the probe scores the weight average in it), with the controller's smoothed decision score
(`combined_ema`: the gold face when it is in charge), the noise band and the average the probe scored:

- the first probe (step 0 with `probe_at_start`) sets the anchor; the state of a tensor that has not stepped yet
  is initialised as the step would;
- accept: `score > anchor_score + band` -> anchor := the weights that scored (the EMA shadow when `lora_ema`
  is on, else the raw weights), `anchor_score := score`, the miss count 0;
- a miss otherwise. No pull while the score rose since the previous probe; after more than `keel_lookahead_grace`
  misses (2): raw weights <- anchor + (1 - pull) * (raw - anchor) with `pull = keel_lookahead_pullback` (0.5), the EMA
  shadow the same way, every Automagic lr mirror *= `keel_lookahead_lr` (0.7, clamped to the rails), and the miss
  count starts over.
  - The second moments and sign histories stay. The data-parallel copies are re-synced after a pull; in the parallel
    race the pull moves the configuration's own parameters, attached at its next wave.
  - With `probe_async` the anchor is the LoRA state that was sent to the probe GPU (`on_probe`'s `weights`), and the
    decision lands up to `probe_every` steps later on the live weights of that moment.

The anchor is the weights that were actually scored, so a pull toward it is a pull toward a measured
likeness, not toward weights 50 images younger (the EMA's lag).

**Held-out lookahead and timestep switches** (`keel_lookahead_holdout`, `keel_lookahead_switch1/2`, `..._lr`). All off
by default, and then nothing above changes.

<details><summary>How the held-out score and the switches work</summary>

With `keel_lookahead_holdout` the same decisions are made on the held-out photos' subject score (`100 * held.subject`
of each region sweep, band and rise band `100 * regionsweep.STALL`) instead of the probes' score; needs
`holdout_images` above 0, and the sweeps read a fourth noise level, 0.9, appended last so the fixed noise of the first
three is unchanged (the held-out best, `holdout_patience` and `region_steer_holdout` then read a mean over four
levels).

A switch changes the timestep sampling at the 1st and the 2nd pull: `trainer.ts_stage` (0, 1, 2) picks a cached copy
of the config with `timestep_sampling` replaced (the run's config is never changed), the stratified deck is rebuilt,
and Keel's progress mark restarts: after a switch the first score sets the mark, and a score above the mark plus the
band counts as progress even when it is below the old anchor, so the new noise gets its chance before it is judged
against the old one.

The anchor stays, and the pull that follows goes back to it. A switch lr (> 0) replaces the pull's lr for that pull.
The early stops are held until the last type is reached, and the stage is saved with the training state
(`lookahead_stage`).

</details>

**Step limits per timestep type and a LoRA at each switch** (`keel_lookahead_stage1_min/max`, `..._stage2_min/max`; 0
= no limit, so with all four at 0 every decision is as above). Stage 1 is the starting type (limits act when
`keel_lookahead_switch1` is set), stage 2 the type after the first switch (when `keel_lookahead_switch2` is set); the
last type has none.

<details><summary>How the step limits work</summary>

Steps count from the step the type began (`ts_starts`, kept by a resume). Below the minimum
`on_probe(..., no_pull=True)` runs as usual (anchor, accept, mark, progress, the miss count) but answers "hold" where
it would have pulled, and keeps the misses, so the first miss after the minimum that is not rising pulls at once.

At the maximum, once per step after the sweep and probe decisions and before the step's state is saved, the trainer
calls `pull_back()` (the same pull as `on_probe`'s: `keel_lookahead_pullback`, the average's shadow, the switch's own
lr else the pull setting, the lock; with no anchor yet the weights stay and the rate is still set), syncs the copies
and switches, even while the score improves.

It acts whichever source the lookahead follows, and with no live source (the "is OFF" case) it is the only way the
timesteps switch, so the early stops wait for it. Never at the last step, after a stop was decided or once the loop is
over; a resume past the maximum switches at the first step after it. Negative values, and a minimum above a maximum,
are refused when they act.

Why each switch happened (`score` or `limit`) is in status `timestep_stage.whys`, the training state and the run
report's noise chain. At each switch, after the pull, the LoRA is saved as
`<job>_switch<1|2>_<type that finished>_<6-digit step>.safetensors` (the weight average when there is one, the save
dtype); a failed save is a warning.

`ckptnames` reads these as kind `switch`, so `keep_checkpoints` and trimming never touch them.

</details>

**Resolution at a pull.** `keel_lookahead_step_up` (needs `resolution_step_up`) ties the resolution stages to the
pulls: every pull (a stall's, or a type's maximum steps) also enters the next resolution stage, after that pull's
timestep switch, and logs one line ("Lookahead pull 2: timestep sampling style -> logit_normal, resolution 0.5 -> 1 MP
(stage 3 of 3)").

The controller's own stall trigger (`step_up_patience`) then steps up nothing, unless the lookahead has nothing to
follow (no probes): it steps up as before, so a run is never held at its lowest resolution. The stop at the highest
stage (`step_up_stop_patience`) is unchanged.

The stage is the step-up's own (`res_stage` in the training state, the controller's `stage`), so a resume keeps it;
the lookahead's state also keeps the pull count. Not with `step_up_holdout` (4.141.0), which has the held-out photos'
score step the resolution up instead: one of the two.

A lookahead on the held-out photos (`keel_lookahead_holdout`) runs with `resolution_step_up` only when
`step_up_holdout` is on, and then both read the same sweeps, taken at the highest resolution.

**Relation to what exists.** `likeness_track_best` saves the best file but training goes on from wherever
it is; `likeness_lr_control` scales the lr by the trend but never moves the weights; `race_follow` is this
across configurations. Lookahead makes a single run the best of its own path.

**Cost.** One fp32 copy of the LoRA (rank 16 on Krea 2: about 90 MB). Phase 2 could keep it on the CPU.

**Risks.** Probe noise: the accept test uses the controller's `likeness_noise_band` on the smoothed score; with
`probe_seeds: 1` the band must be wide (the `noise_files` check measures it). A run whose score climbs slowly but
steadily is never pulled (every probe accepts); a run that oscillates is damped to its best.

A pull after a plateau can undo a dip that would have recovered: `race_patience_rising`'s logic (stay while still
rising from the previous probe) applies: no pull while the smoothed score rose since the last probe.

### E. LoRA gauge preconditioner

**Idea.** `B A = (B S)(S^-1 A)` for any invertible r x r `S`; Adam is not invariant to that
reparameterisation, so one factor tends to dominate (LoRA-RITE, ICLR 2025). Riemannian preconditioned LoRA
(Zhang & Pilanci, ICML 2024) restores it with two r x r solves per layer:

```
g_up   <- g_up   (A A^T + delta I)^-1        A = lora_down [r, in]
g_down <- (B^T B + delta I)^-1 g_down        B = lora_up   [out, r]
```

and reports better quality and stability on a 6-image SD 1.5 fine-tune, with equal lrs for both factors
(so LoRA+ is not needed; RulZ AI Trainer's Automagic already ignores it).

**Mechanism (as built).** `build_optimizer` passes Keel the `(down, up)` pairs from the injected modules
(`lora.lora_pairs`); the solves run in `step()` on the accumulated gradient, after the trainer's clipping and before
the second moment.

`delta = keel_gauge_eps (0.01) x` the larger of the two Grams' mean diagonal: with `lora_up` at zero (its start)
`lora_down`'s gradient is zero too, and while a factor is still small its preconditioner is about the identity, so
there is no blow-up through a near-zero Gram. A race that switches a wrapper to LoKr leaves empty LoRA tensors, which
the step skips.

**Cost.** Two r x r inversions per LoRA layer per step: nothing. LoKr / OFT / DoRA magnitudes: untouched.

### F. Cautious mask

**Idea.** Zero the update where its sign disagrees with the current gradient (Liang et al., ICLR 2026, "one
line of code"; 1.3-1.5x sample efficiency on LLM pretraining with AdamW and Lion), so the step keeps a
non-negative inner product with the gradient.

**What it can act on here.** Every scaling in Automagic 4's step is positive (the second-moment normalisation,
the trust-region clip, the sensitivity balance), and so are A's gate, B's band weight and C's gain: the update's
sign is the gradient's sign and the mask would never fire on them. What can flip a sign is the gauge
preconditioner (E), which mixes the r directions of a factor; a later non-diagonal mechanism would be the same.

**Mechanism (as built).** The mask is applied to the preconditioned gradient against the raw one, in `precondition()`:
`g_pre *= (g_pre * g_raw > 0)`. Since everything after it is positive that is the mask on the update, except that the
masked elements also leave the second moment (where they would have counted at the raw sign) and the sensitivity
measurement.

No rescale by the surviving share: the normalised step does not depend on the gradient's scale. The kept share is
logged every 250 steps; well under 1 means the preconditioner is fighting the gradient (raise `keel_gauge_eps`).

**Cost.** None.

### Phase 2 (not in the first build)

- **Identity lock-in.** After a lookahead accept, decay tensors with a high face share toward the anchor
  (EWC-shaped, like [`finetune_anchor`](../rulztrainer/finetune.py) but toward the best likeness rather than the
  base model), so late training keeps gaining flexibility without eroding the face.
- **Flatness for Turbo transfer.** The LoRA trains on Raw / dev and is used on a distilled Turbo model, at
  strength below 1, and stacked with other LoRAs: all shifts in the weights a flat minimum survives.
  Flat-LoRA's random full-rank perturbations cost forward time and report modest gains; cheaper: sample the
  training-adapter / turbo strength per micro-batch, which the consensus gate then treats like any other
  nuisance variation.
- **Per-element face gain** (factored row/col face energy).
- **Every GPU's photos in the consensus** (phase 1b above).

### Set aside

- Muon-style orthogonalised updates: mixed results on LoRA (PoLoRA finds Muon per factor does not beat
  Adam reliably).
- PCGrad / NashMTL across noise bands: one momentum buffer per band is too much state.
- The ArcFace gradient inside the optimizer: the gaming risk the gold judge was built against.

## 5. Where it plugs in

| place | change |
|---|---|
| [config.py](../rulztrainer/config.py#L61) `OPTIMIZERS`, `AUTOMAGIC` | add `keel` (it owns its lr like Automagic: no schedule, LoRA+, per-image lr) |
| [config.py](../rulztrainer/config.py) | the `keel_*` options (section 6) and their validation |
| [trainer.py](../rulztrainer/trainer.py#L777) `build_optimizer` | construct `Keel(params, pairs=..., **automagic kw, **keel kw)`; pairs from the injected LoRA modules |
| [trainer.py](../rulztrainer/trainer.py) step loop (and `race_parallel.py`'s) | `observe(sigma)` before each backward of the primary copy in `work()` and before the DOP pass (built; the parallel race observes per step); `gather()` before `reduce_grads` and `clip_grad_norm_` (built); paired sigma through `draw_sigmas` when `keel_pair_sigma` (built; the DOP pass shares it) |
| [lora.py](../rulztrainer/lora.py#L886) `_added` | the face tap (`_tap_face`: the output hook with `h` kept), armed per micro-batch by `work()` with the face token masks (built) |
| [trainer.py](../rulztrainer/trainer.py) `run_probe` | `on_probe(score, band, ema)` after the decision, with the raw weights back (built); the parallel race passes its configuration's average |
| [multigpu.py](../rulztrainer/multigpu.py#L64) `reduce_grads` | `take=` callback: `Keel.take_replica` scales each replica's sum by the step's band and counts it as one vote (built) |
| [race.py](../rulztrainer/race.py#L79) | `keel_*` in the settings a race row may change |
| [race.py](../rulztrainer/race.py#L980) `follow_leader` | nothing: `type(wo) is type(vo)` already makes Keel its own kind; the anchor rides in `state[p]` |
| README | a *Keel* section under *Self-tuning optimizers*, the Wizard's optimizer choice |
| tests | `tests/test_keel.py` (section 8) |

## 6. Options

```yaml
optimizer: keel                 # Automagic 4 + the switches below; automagic_* options apply as well
keel_consensus: 0.5             # 0 = off .. 1 = hard AND-mask; gate = (1 - c) + c * agree^power
keel_consensus_power: 2.0
keel_consensus_mode: auto       # sign | magnitude | auto (sign for keel, magnitude for keel_fb)
keel_history: 0.0               # 0 = off .. 1; the history gate (keel5 / keel5_fb), works at gradient_accumulation 1
keel_pair_sigma: true           # one sigma per step for all of its micro-batches
keel_bands: 8                   # noise bands (logit sigma); 1 = band normalisation off
keel_band_weights: ""           # "" = flat | identity | subject | 8 numbers
keel_face_gain: 0.0             # exponent on (face share / median); 0 = off
keel_face_gain_max: 2.0         # the gain stays within [1/max, max]
keel_face_gain_beta: 0.9
keel_body_weight: 1.0           # keel_fb: the body share's weight against the face's in the gain (0 = face only)
keel_lookahead: false           # needs probes with face_refs; accept / pull-back on the gold score
keel_lookahead_pullback: 0.5
keel_lookahead_lr: 0.7
keel_lookahead_lr_to: 0.0       # an absolute lr for every pull, below automagic_max_lr; 0 = multiply by keel_lookahead_lr
keel_lookahead_lock: false      # after a pull, lower each group's max_lr to the pulled lr for the rest of the run
keel_lookahead_grace: 2         # probes before the first pull
keel_lookahead_holdout: false   # follow the held-out photos' subject score (region sweeps) instead of the probes
keel_lookahead_holdout_band: 0.5  # points the held-out score must rise to count as a gain / rising (0 = any rise)
keel_lookahead_switch1: ""      # timestep sampling to switch to at the 1st pull ("" = none)
keel_lookahead_switch1_lr: 0.0  # lr set at the 1st pull (0 = the normal pull setting)
keel_lookahead_stage1_min: 0    # steps the starting type runs before a pull can switch it (0 = no limit)
keel_lookahead_stage1_max: 0    # steps after which it switches even while the score improves (0 = no limit)
keel_lookahead_switch2: ""      # the same at the 2nd pull (needs switch1)
keel_lookahead_switch2_lr: 0.0
keel_lookahead_stage2_min: 0    # the same limits for the type after the 1st switch
keel_lookahead_stage2_max: 0
keel_lookahead_step_up: false   # each pull also steps up to the next resolution (needs resolution_step_up)
keel_gauge: true                # r x r preconditioner on LoRA pairs
keel_gauge_eps: 0.01
keel_cautious: true
```

Defaults for the first build: E and F on (cheap, well-evidenced), A at 0.5 with paired sigma, B on with flat
weights, C and D off until raced. The Wizard keeps recommending adamw8bit until the race says otherwise.

`optimizer: keel_fb` is the face-and-body version: the same class with `body_weight = keel_body_weight` and the
magnitude vote by default, raceable as its own row against `keel`.

Four of the six mechanisms lean toward the face in plain Keel: the gain (the face box alone), the sign vote (face
crops out-vote body photos on the body-serving weights), the `identity` band preset (it halves the high-noise bands
where the build is decided) and the lookahead's decision score (`face_weight` 0.7 / `body_weight` 0.3, a controller
setting: set them equal with `keel_fb`; the log says so when the lookahead is on).

The gauge preconditioner, the cautious mask, the band normalisation itself, paired sigma, the hook and the lookahead's
mechanics are region-neutral.

### 6.1 Keel on Automagic 3 (`keel3`, `keel3_fb`)

`optimizer: keel3` is Keel on Automagic 3's lr controller instead of Automagic 4's, and `optimizer: keel3_fb` is its
face-and-body version (body share in the gain, magnitude vote), related to `keel3` as `keel_fb` is to `keel`. Why:
Automagic 4 is unstable on some models (ostris advises Automagic 3; the trainer warns when `automagic4` is chosen), so
Keel's mechanisms are offered on the stabler controller.

In the code Keel's body is a mixin (`_KeelMixin` in `optimizers/keel.py`) that `Keel` puts on `Automagic4` and `Keel3`
on `Automagic3`: the gauge preconditioner, the cautious mask, paired sigma and the noise bands, the consensus gate
(both votes), the lookahead and the face-token gain (with the body share in `keel3_fb`) are the same code, with the
same settings and defaults.

What differs, all of it from Automagic 3 and not from Keel:

- The lr follows Automagic 3's extremes-only vote: only a window of all-agreeing signs votes up and a window of
  perfect alternation votes down, weighted by the update's size; the pooled vote moves the lr by `exp(vote)` with no
  cap (no `max_vote`). Automagic 4's graded vote and its `automagic_vote`, `automagic_max_lr_change` and
  `automagic_sensitivity_quantile` settings do not apply to `keel3` / `keel3_fb`.
- No sensitivity balance: the step of the most sensitive weights is not capped.
- Automagic 3's step is whole-tensor (no bucketing, no row slabs): slower than Automagic 4's, and the fine-tune
  memory table counts it as `automagic3` (18 bytes per weight). `automagic_compile_slabs` (Automagic 4's row-slab
  update through torch.compile, for fine-tunes) does not apply to `keel3` / `keel3_fb` either; on `keel` and
  `keel_fb` the band weight enters it as a 0-dim tensor, so a weight that changes every step compiles nothing new.
- The band weight and the consensus gate / face gain reach Automagic 3's update at the places they reach Automagic 4's:
  the gate before the sign history (the vote sees the gated size), the band weight after the vote and before weight
  decay (`Automagic3.update_gain` and `_element_gain`, which are neutral on plain `automagic3`).

With every switch off `keel3` is Automagic 3 to the bit (test_keel asserts it), and `keel3_fb` with the magnitude
vote and the gain off the same. A state resumes between `automagic3`, `keel3`, `automagic4` and `keel` (the extras
start empty; Automagic 4 and Keel measure their sensitivity reference on the first step).

Not measured: `keel3` and `keel3_fb` have never been run on a real model or GPU; only the CPU tests ran. Race them
against `keel` and `automagic3` (one change at a time) before relying on them.

## 7. State, resume, race

- `state_dict()` adds per parameter: `band_ms` and `band_n` ([bands + 1] fp32, built), `anchor` and `anchor_score`
  (fp32, when D is on, the score mirrored per tensor; built); `agree` (int8) is a per-step buffer on the optimizer,
  not state (built).
  - Automagic 4 resumes under Keel (the extras start empty: a measurement step for the bands, no anchor until the next
    probe), and a Keel state resumes under Automagic 4 (extras ignored), the way Automagic 3 and 4 already resume
    under each other; a Keel state with the lookahead off drops the anchor.
- Keel hyper-parameters are not restored from a state (like Automagic's): a race may change them on resume.
- In a race every configuration owns its optimizer; `follow_leader` copies the full state including the
  anchor when both are Keel, and starts over otherwise (the log says so, as today).
- `apply_lr_ratio` ([likeness.py](../rulztrainer/likeness.py#L687)) scales the lr mirrors by the presence
  of `get_avg_learning_rate`: inherited, works unchanged.

## 8. Validation

Baseline first: the README says Automagic 4 against adamw8bit on likeness "is not measured yet". Everything
below is a race with `race_drop_confidence: 0.9`, `probe_seeds: 4`, `face_gold: auto`, `copy_check: on`, on
the 12-photo set and the 8-image synthetic set the README's other measurements used, at 512 px, rank 16,
int8, one card.

| race | rows | reads |
|---|---|---|
| R0 baseline | adamw8bit, automagic4 | the bar |
| R1 cheap pair | automagic4, keel (E+F only), keel (E), keel (F) | E and F each earn their place or go |
| R2 bands | keel (R1 winner) + B flat, + B identity weights, with and without `keel_pair_sigma` | B |
| R3 consensus | keel_consensus 0, 0.3, 0.6, 1.0 at K = 4 | A; SSCD must not rise |
| R4 face gain | keel_face_gain 0, 0.5, 1.0 | C |
| R5 lookahead | keel_lookahead off / on, pullback 0.3 / 0.5 | D |
| R4b face + body | keel (R4 winner) vs keel_fb, then keel_fb with `keel_consensus_mode: sign`, `keel_body_weight: 0` and `keel_band_weights: subject` one at a time, `face_weight` = `body_weight` | the body probe must gain without the face probe losing |
| R6 transfer | R5 winner probed on Turbo (`sample_model_path`), at strength 0.8, with a style LoRA via `sample_lora` | the goal's second half |

A row wins when its smoothed gold score beats the others by more than the paired-seed noise (the `noise_files` check
sizes it), its SSCD similarity is not above the baseline's, and R6 holds.

Unit tests: Keel with every switch off equals Automagic 4 bitwise; the gate under fair random signs averages
`floor + (1 - floor) * E[a^power]`; the gauge solve is invariant to `B A = (B S)(S^-1 A)`; the band RMS equalises two
bands of different scale; a reject pulls raw and EMA weights by the right fraction and leaves the moments; `gather()`
reproduces fp32 accumulation to 1 ulp.

## 9. Build order

1. **M0** R0 baseline race (no code).
2. **M1** (built) `keel.py` = Automagic 4 + E + F, `pairs` from `build_optimizer`, config, WebUI, README,
   `tests/test_keel.py`. No trainer-loop changes. R1 is still to run.
3. **M2** (built) `observe(sigma)`, bands, paired sigma (`draw_sigmas` in both step loops, the DOP pass),
   `Automagic4.update_gain`, config, WebUI, README, tests. R2 is still to run.
4. **M3** (built) the accumulation hook (armed per step), `agree`, the gate through
   `Automagic4._element_gain`, `gather()` in the step loop, `observe` per backward, the bands per micro-batch.
   R3 is still to run.
5. **M4** (built) `on_probe`, the anchor with its score mirrored in the state, the EMA pull, the replica sync
   after a pull. R5 is still to run.
6. **M5** (built) the LoRA face tap, `face_energy`, the per-pair gain through `_element_gain`, the layout taps
   without an alignment loss, compile off with the gain. R4 is still to run.
7. **M5b** (built) the face-and-body version: `body_token_mask`, the body energy in the tap, the two-region
   gain, the magnitude vote with the replica path, the `subject` preset, `keel_fb` in the config, race, WebUI and
   README. R4b is still to run.
8. **M6** README, the Wizard recommendation (if a race earned it), phase 1b, phase 2 candidates.

M1-M3 are a few hundred lines on top of Automagic 4 and touch the trainer only at the step loop; M4 and M5
are the invasive ones (the probe path, the LoRA layer).

## 10. Open questions

- Should the consensus gate feed the Automagic vote with the gated magnitude (elements that rarely agree
  stop voting) or the raw one? The design says gated; the race decides.
- Face share per tensor or per element first? Per tensor is safe and cheap; per element is where the
  background-only elements inside a tensor would be reached.
- The band normalisation makes `loss_weighting` a content choice, not a scale one; the Wizard's text for
  `min_snr` needs a sentence once Keel is the recommendation.
- Lookahead and `likeness_curriculum` both react to the same probe; a pull resets the curriculum's bias or
  leaves it? Leave it (it belongs to the data, not the weights), and say so in the log.
- Should the magnitude vote become plain Keel's default too? It removes an artefact that also costs the face in
  full-body shots; R3 rerun with `keel_consensus_mode: magnitude` decides. Should `keel_fb` change the probes'
  `face_weight` / `body_weight` itself? Left to the user (they are the controller's, not the optimizer's).

## References

- LoRA-RITE: https://arxiv.org/abs/2410.20625 (ICLR 2025)
- Riemannian Preconditioned LoRA: https://arxiv.org/abs/2402.02347 (ICML 2024)
- Learning explanations that are hard to vary (AND-mask): https://arxiv.org/abs/2009.00329
- SAND-mask: https://arxiv.org/abs/2106.02266
- Cautious Optimizers: https://arxiv.org/abs/2411.16085 (ICLR 2026)
- Lookahead Optimizer: https://arxiv.org/abs/1907.08610
- Flat-LoRA: https://arxiv.org/abs/2409.14396
- Min-SNR: https://arxiv.org/abs/2303.09556; Addressing Negative Transfer in Diffusion Models:
  https://arxiv.org/abs/2306.00354; Adaptive non-uniform timestep sampling: https://arxiv.org/abs/2411.09998
- EDM2 (per-noise-level uncertainty weighting): https://arxiv.org/abs/2312.02696
- PoLoRA (Muon on LoRA, negative): https://www.alphaxiv.org/abs/2607.17620
- ai-toolkit Automagic 3 / 4 (the base): https://github.com/ostris/ai-toolkit
