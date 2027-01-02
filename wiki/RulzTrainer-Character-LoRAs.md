# Character LoRAs

Training a person (or a character) is where RulZ AI Trainer does the most. It can **measure** how much the samples look
like your references, and use that number to keep the best checkpoint, steer the learning rate and compare setups.

Each step below starts with the short version; open the boxes under it for how it works and the settings.

## 0. How much of the person? (Wizard)

The Wizard's first page asks what the likeness should cover, from **Face only** to **Body only**, and sets the training and scoring to match.

<details><summary>More details</summary>

On the Wizard's first page (Start), the focus cards ask what the likeness should cover. Each choice sets the loss weights
(the face region and the whole-person region), the share of the face and body scores in the overall score, the crops,
the probes and the references:

| Focus | Loss face / person | Score face / body | Crops | Probes |
|---|---|---|---|---|
| **Face only** | 3 / 1 | 100% / 0 | face | face only, no body prompt or references |
| **Face focus** (the recipe) | 3 / 1.5 | 70% / 30% | face + bust | both |
| **Face and body** | 1.5 / 1.5 | 50% / 50% | face + bust | both |
| **Body focus** | 1.5 / 3 | 30% / 70% | face + bust | both |
| **Body only** | 1 / 3 | 0 / 100% | none | body only, no face prompt or references |

- Face focus (marked *Recommended*), Face and body and Face only are always offered; **Body focus** and **Body only**
  show when the **Advanced** switch is on.
- The face/body curriculum is on for the three in the middle.
- Switching to Face only or Body only empties the references and prompt it does not use, and switching back restores
  yours. A loaded config opens on the focus its weights describe.
- Face only is also the quickest: each probe renders one picture instead of two.

</details>

<details><summary>Training a style or an object instead</summary>

The first page also asks what you train: a **character / person** (this page), a **style** or an **object** (since
4.19.0). A style or an object skips the identity recipe and the likeness probes, so there are no references, no
automatic score and no best-checkpoint pick; samples are made at every checkpoint and you pick by eye, in **Test
LoRAs** or with **Blind compare** (see [Previous runs](RulzTrainer-Previous-runs)).

</details>

## 1. Pick references

Tick **Face ref** on photos with a clear face and **Body ref** on photos that show the body. These are what samples are compared with.

<details><summary>More details</summary>

- **Where:** on the **Dataset** tab.
- **Face ref:** pictures with a clear face.
- **Body ref:** pictures that show the body from the neck to mid-thigh or lower (three-quarter and full-length shots;
  vary the outfits).
- **Folders** work too (`face_refs` / `body_refs`).
- **A whole dataset of the run:** click **Add a training dataset** under the Face or Body references field (Likeness
  section or the wizard; since 3.49.0). It lists the datasets ticked for the run and adds the chosen one's folder as a
  new line, so you need not type its path.

</details>

## 2. Two scores

Every test picture gets a **face** score and a **body** score: how much it looks like your reference photos. A same-person face match is typically 50% or more.

<details><summary>The face score</summary>

**Face**: the largest face in the image, embedded with InsightFace (ArcFace), compared with every reference face; the
best match counts. A same-person match is typically 50% or more.

- **Left unscored** (the log says why), since 3.19.0: a probe or sample picture where a second face is at least 60% the
  size of the largest one, which may then be the wrong person, or where the largest face is under 48 pixels on its
  shorter side.
- ***Face score model*** (`face_model`) picks the recognizer for the likeness score: ArcFace R50 (`buffalo_l`, the
  default) or ArcFace R100 (`antelopev2`, about 360 MB, downloaded once), which showed training progress about 1.4 times
  as clearly on one test set. Its numbers are on their own scale, so compare runs within one model.
- The dataset's face analysis, identity alignment and the identity loss stay on `buffalo_l`.

</details>

<details><summary>The body scores you can pick</summary>

| Body score | What it compares |
|---|---|
| `appearance` (default) | how the body looks: hair, build, skin and clothing |
| `proportions` | skeleton ratios in the flat picture |
| `skeleton3d` (*proportions 3D*) | bone lengths in 3D |
| `smplx` (*SMPL-X body shape*) | measured girths and limb lengths |
| `smplx_ratio` | nine neck-to-knee measurements |
| `anchored` | how far the picture moved from the base model's people toward your photos |

**Appearance and proportions**

- **Body** (default `appearance`): the body from the neck to mid-thigh, turned upright and cut out from the background
  (no head), embedded with DINOv2 and compared with the references that show the same part of the body. Hair, build,
  skin and clothing count. A portrait with no hips in the frame gets no body score.
- The `proportions` option compares skeleton ratios from MediaPipe, optionally with SAM 3 silhouettes (SAM 3 is gated on
  Hugging Face: accept its license and log in, or it falls back to MediaPipe).

</details>

<details><summary>Build, whatever the pose or clothing (skeleton3d, smplx, smplx_ratio)</summary>

These score build rather than look, so clothing, skin and nudity don't count.

- **`skeleton3d`**, *proportions 3D*: takes bone-length ratios from MediaPipe's 3D landmarks (a bent leg is still the
  same leg) and silhouette widths only where the person stands upright facing the camera.
- **`smplx`**, *SMPL-X body shape*: fits the SMPL-X body model with [NLF](https://github.com/isarandi/nlf) and measures it
  in its T-pose: bust, waist, hip and thigh girths and limb lengths over the height, and waist / hip.
- **`smplx_ratio`**, *SMPL-X proportions* (since 3.19.0): the same NLF fit as *SMPL-X body shape*, measured as nine
  neck-to-knee measurements (shoulder width; torso, thigh, upper arm and forearm length; chest, waist, hip and thigh
  girth) and compared with your references' median by log ratio instead of through their spread.

**The two SMPL-X scores need** pictures down to the knees and NLF's model, downloaded by hand because of its
noncommercial license: put `nlf_l_multi_0.3.2.patch6.torchscript` (550 MB, from the v0.3.2 release) in `models/nlf/`.

**How `skeleton3d` and `smplx` compare:** against the references' own spread. A measurement that varies between your
photos counts for little. Your photos' own level (each scored against the others) uses that same spread; before 2.44.1,
with only three body references, it read far too high (about 90% instead of about 60%).

**Tested on one woman's photos and 32 runs:**

- The 2D `proportions` scored a stranger *above* her own photos.
- The 3D skeleton put a stranger at her level (adults' bone ratios differ less than the estimates' noise).
- SMPL-X separated them (a stranger 32, her photos 68) and rose about 16 points with training, mostly from the waist,
  bust, hip and thigh girths. For build, use SMPL-X with a few full-length photos among the body references.

**`smplx_ratio` on one woman's photos and 26 runs:** it told her photos from the base model's woman about as clearly (8.4
against 10.8 seed-noise units) and showed training progress about 1.5 times as clearly (4.9 against 3.2).

</details>

<details><summary>Measured from the base model (anchored, since v2.35.0)</summary>

**Body, anchored** (`anchored`): the `appearance` body window with its photographic look taken out (each colour channel
evened out, then shrunk and enlarged so grain and sharpness drop out), embedded with SigLIP 2 and DINOv2.

Instead of matching your photos, it measures how far the picture has moved from the base model's people toward them, on a
straight scale:

- **0 = the base model** (the step-0 body probe without your LoRA, rendered with 8 seeds for this; the probe runs even
  with *probe at start* off);
- **100 = your body references' average**.

**Tested on five runs of one woman:** every other body score rated her own photos at or below the base model's renders,
because her photos differ more in pose, outfit and light than the base model's woman differs from her. *anchored* told the
trained samples from the base model's in 96% of pairs (*appearance* 80%, the proportion scores 34-59%).

- A probe in one fixed outfit and scene stays well below 100 (her own photo in the probe scene scored about 40), so
  compare runs and checkpoints with each other.
- It downloads about 1.9 GB of models once and uses about 0.4 GB of GPU memory.
- Tested on one character so far, so `appearance` stays the default.

</details>

<details><summary>The 0 to 100 scale for both</summary>

Raw, the two live on different scales, so the likeness scale is **normalized**. Everything the controller does, and
everything the Monitor shows, uses that scale:

- **0 = what a stranger scores** (the step-0 probe of the base model without your LoRA, rendered on at least 4 seeds,
  *Step-0 seeds*);
- **100 = what a typical reference scores against the others**, capped at 100.

**The face scale is stretched.** A face score saturates: a decent likeness already matches your references, so on the
plain scale the face hit 100 early while the pictures still improved, and read far above the body for pictures that look
equally close.

- The face's 100 therefore sits 1.35 times as far above a stranger as your references do (`face_scale_span`), and the
  face score is raised to the power 1.5 (`face_scale_curve`).
- A face that used to read 90 now reads about 54, your references' own face level reads about 64, and the score keeps
  climbing past it.

**So is the body scale** (since v2.2.0; `body_scale_span` 1.35, `body_scale_curve` 1.5). With only the face stretched the
body hit 100 while the face read 50-60: a body score saturates too, because a probe that copies your photos' outfit and
setting matches them better than your references, in their different outfits, match each other.

- Now your references' own level reads about 64 on both, so a body at 100 and a face at 55 no longer happen for pictures
  that look equally close.
- Set both numbers of a kind to 1 for its old scale. Runs saved before these changes used the plain scales.
- The *anchored* body score is on the likeness scale already and is used as it is: the body span and curve don't apply.

</details>

## 3. Likeness probes

Every few steps (once you turn it on) the trainer makes a headshot and a full-body test picture and scores them. It can keep the best checkpoint, stop early and steer the learning rate from those scores.

Set **Probe every N steps** (it is off by default). Use the same references and prompts for a whole run so the numbers compare.

<details><summary>What a probe does, and what the controller can do with it</summary>

Each probe renders a fixed-seed headshot and full-body image as the samples render (since 5.32.0 a new setup follows
[Fizgig's preview recipe](RulzTrainer-Training-options#preview-recipe-fizgig-or-classic-5320)), scores them, smooths the scores
and records them. The last step is always probed too, so the final LoRA has its own score. The scores never enter the
loss.

The controller can, each on its own switch:

- keep `<job>_best.safetensors` at the best smoothed score;
- keep `<job>_best_face.safetensors` and/or `<job>_best_body.safetensors` at the best smoothed face or body score
  (two more switches, off by default, independent of the overall best);
- stop after N probes without improvement (off by default);
- nudge the learning rate up or down with the trend (with any optimizer, Automagic included);
- when the face lags the body (or the other way round), sample close-ups more often and shift the noise levels.

***New best on any rise*** (off by default): normally a best file is replaced only when the smoothed score beats it by
more than the noise band, so the log can show a score slightly above "best" without a new save. Switched on, any higher
smoothed score replaces it. Early stop still counts only a rise beyond the band as progress.

</details>

<details><summary>What shapes a probe score</summary>

Each is explained on [Training options](RulzTrainer-Training-options):

- **Probe prompt presets and the prompt check** (3.2.0): preset headshot and full-body prompts with your trigger word
  filled in, and a count of how many probe pictures still show what their prompt asks for. See
  [Probe prompt presets and the prompt check](RulzTrainer-Training-options#probe-prompt-presets-and-the-prompt-check).
- **Lost body renders count as zero** (`likeness_framing`, on by default, since 3.4.0): a full-body probe picture that
  no longer shows a body scores 0 in the body score, so a best checkpoint cannot be set by the few pictures that still
  show one. See [Trigger-off pass and probe framing](RulzTrainer-Training-options#trigger-off-pass-and-probe-framing).
- **Noise band** (`likeness_noise_band`, 1 point by default): a change smaller than this does not count as progress.
  Measure it for your probe seeds with the noise check (4c).
- **Past your references** (since 3.19.0, logged only): the normalized score stops at 100, so it cannot show a probe
  that matches your references better than they match each other, which can mean the LoRA is copying them. Each probe
  record in `likeness.jsonl` keeps `face_over` / `body_over` (and `gold_over` with the gold face scorer): 0 = the
  stranger, 1 = your references' own level, unclipped. A probe above 1 writes a line to the log; it decides nothing.

</details>

<details><summary>Gold face scorer: a second judge</summary>

**Why.** The probes judge the face with ArcFace. The reward stage (3b), the identity loss on its *arcface* backend and
identity alignment train against that same ArcFace, so they can raise its score without the face looking more like the
person.

**What.** The **Gold face scorer** (`face_gold`, *auto* by default) then adds AdaFace, a second recognizer that nothing
trains on (since 3.14.0; about 460 MB, downloaded once; a fraction of a second per probe face). It scores the same faces
against your face references on its own scale.

- With *Best checkpoint, early stop and race follow it* (on) its score takes ArcFace's place in those decisions; the lr
  control and the curriculum keep ArcFace.
- The Monitor draws it as a dashed **face (AdaFace)** line next to ArcFace's face line: ArcFace pulling away from it is
  the warning sign.
- *auto* also turns it on for the probe noise check (4c); *AdaFace, always* or *FaceNet, always* turns it on for any run.
- Before 3.14.0 it was FaceNet, which you can still pick (*FaceNet, always*). AdaFace told two people's photos apart as
  well as ArcFace and far better than FaceNet, and held up better on the small faces of full-body pictures.
- The AdaFace weights are for non-commercial research use, like InsightFace's ArcFace models.

</details>

<details><summary>Export spreadsheet, and after the run</summary>

**Export spreadsheet** (Monitor, *Likeness probes & controller*, during or after a run) downloads the run's probe
scores as an Excel file: every probe's smoothed and per-probe face, body and combined score, the best one, the raw
similarities, and the run's scale on its own sheet.

- The scores are formulas, so changing a span, curve or weight there rescores the run.
- In a race each configuration gets its own sheets.
- Since 2.44.1 the smoothed columns start at the first probe that has a score; before, a first probe without one started
  them at 0.

Every run's scores are kept after it ends: overlay any number of runs on the **Previous Runs** tab (see
[Previous runs](RulzTrainer-Previous-runs)).

</details>

## 3a. Self-training on its best pictures

Halfway through, the trainer makes its own pictures, keeps the ones that look most like the person and trains on those too. Off by default.

<details><summary>More details</summary>

**Self-train on its best pictures** (`selftrain`; Likeness probes section, *Likeness-filtered self-training*; or the
Wizard's experimental extras) runs once halfway through the steps (`selftrain_at`, `0.5`; `0.5, 0.75` for two rounds):

1. the LoRA draws 32 pictures of your person over varied close-up, upper-body and full-body prompts;
2. pictures with several faces, no face, an unsure or cut-off face, or blurrier than your photos are left out, and
   so are pictures that copy one of your photos (the copy check, below);
3. the rest are scored like the probes; only those above both the floor (60) and the probes' current score are kept,
   best first, no near-copies, at most a fifth of your photos;
4. they train beside your photos at half weight, with their prompt as the caption, until the end or the next round,
   which replaces them.

- **Cost:** a few minutes (one round of renders).
- **Limits:** it shows the LoRA its own best pictures of the person in scenes your photos never had, but it can only teach
  what the LoRA already draws on a good seed. Training on its own output can copy its flaws, so the share stays small and
  the rounds few.
- **Check it:** look at the kept pictures in `<job>/selftrain/` (`selftrain.json` says why each other one was left out)
  and race it against a run without it.

</details>

<details><summary>Copy check, and near-duplicate photos</summary>

**Copy check** (`copy_check`, *auto*: on with self-training; *Copy check (SSCD)* in the same section). A LoRA trained on
a few photos can learn to redraw one of them, with the same pose, outfit and background, and self-training would teach
that copy again.

- SSCD, a copy detector (about 99 MB, downloaded once; about 40 ms a picture on the GPU), compares every self-training
  picture with your photos and leaves out one above the **Copy limit** as "copies a photo".
- **The limit:** `copy_max`, 0.5; raised to your photos' own typical match among themselves + 0.1 when they already look
  alike, as in one shoot in one room.
- **For scale:** a flipped copy of a photo scores about 0.94, a crop of one about 0.55, an unrelated picture about 0.
- The probes log their closest photo too ("copy" on the Monitor's probe line); that decides nothing.
- *on* turns it on for any run with probes.

**Near-duplicate photos.** Before training, unless the copy check is off, the trainer compares your training photos
with each other and names any two that match above the copy limit, in the log and on the Monitor.

- Such a pair is nearly one picture shown twice, so it is trained about twice as often as one photo and is the likeliest
  to be memorised.
- It only warns: to act on it, remove one photo of the pair and start again.
- At the default *auto* setting, a run with two or more photos downloads the copy detector (about 99 MB, once).

</details>

## 3b. Second stage: likeness reward fine-tuning

An optional stage after training that rewards the pictures that look more like the person.

<details><summary>More details</summary>

`reward_steps` (Likeness probes section, *Second stage*; or the Wizard's experimental extras) adds a stage after the regular
steps that trains on likeness itself, after Flow-GRPO (NeurIPS 2025):

1. the LoRA renders a group of pictures (4) of a new prompt from different seeds, with a stochastic sampler;
2. the probes' scorers rate each one's likeness (face and body, on the normalized scale);
3. the pictures are compared within the group, and the moves that led to the better ones are made more likely, the
   worse ones less, with a KL penalty that keeps the LoRA near the first stage's.

It aims straight at what you want, over prompts the photos never had, but it is the most expensive stage (every step
renders a group of pictures) and it can learn what the scorer likes more than what a person sees. Keep the probes on
(they keep the best checkpoint and can stop it) and look at the results.

On Krea 2 with a 16 GB card a reward step took about 77 s. With **steps 0** and a LoRA in *Resume from*, it runs alone,
for example on a race winner's file.

</details>

<details><summary>Files, the gold face and its own probes</summary>

- **Gold face scorer:** AdaFace (see 3) is on for this stage by default: it, not the ArcFace the stage trains on, picks
  the best checkpoint, and the log warns when ArcFace runs more than 10 points further ahead of it than when the stage
  began.
- **Files:** the first stage's LoRA stays `<job>.safetensors`; the stage saves `<job>_reward_<step>`,
  `<job>_reward.safetensors` and, when a probe beats the best so far, `<job>_reward_best.safetensors`.
- **Closing probe:** it scores the stage's final LoRA when its last step wasn't already probed, so the chart always shows
  where the stage ended.
- **Probe every (reward steps)** (`reward_probe_every`, since 4.6.0; needs face or body references) gives the stage its
  own probe cadence (1 = after each reward step), even when **Probe every** is 0. Those probes only watch and never end
  the stage; after each one the log and the Monitor say how many points the likeness moved since the stage began and how
  much the probe pictures changed.

</details>

## 4. Race setups against each other

Not sure which settings are best? A race trains several setups in one run and drops the weakest after each round of probes.

<details><summary>More details</summary>

Not sure about rank, learning rate or LoRA vs LoKr? **Configuration race** trains several rows in one run; each trains
until its next probe, then the next one does, and after every round the lowest-scoring one is dropped (when it is far
enough behind, see *Smallest gap to drop* below). The winner trains on to the end with the run's own file names.

- **Two GPUs:** *One configuration per GPU at the same time* runs two contenders side by side.
  Before 5.29.0 a probe or a round of samples could copy one contender's weights over another's (same kind and rank of
  LoRA); run such a race again before you trust its winner.
- **Race table** (Monitor): each contender's scores and the step they were probed at, and a **Drop** button that takes one
  out by hand.
- **Likeness chart:** each contender's face, body and combined lines in its own colour, named after it.
- **Gallery:** the same generation of every contender side by side.

</details>

<details><summary>The race wizard</summary>

On the Wizard's last page answer *Yes* to experimental settings and turn on *Configuration race*.
The usual pages set up the base racer; below the switch you then set:

1. **Racers:** how many, which settings may differ between them (anything a race row may change, including
   self-training and the seed), and a card per racer with a field for each, filled in with the base value. Change only
   what that racer should do differently.
2. **Race rules:** drop the lowest after each round (and after how many warm-up rounds, the smallest gap that counts,
   and whether only when the probe seeds agree), and drop a racer when it stops improving (and after how many probes),
   with the cost in training steps.

The review offers *Start the race*, or *All settings* to continue on the Train tab, whose Configuration race
section has the same rows.

</details>

<details><summary>When a racer leaves, and who wins</summary>

**Slow starters.** Some settings learn slowly but end higher, and dropping the lowest each round cuts them early. Two
switches in the race section change that:

- **Drop each one when it stops improving** (`race_patience_drop`, with *Probes without improvement*, 3): a contender
  leaves once its own probes have not improved for that many in a row, however it compares with the others, and the
  rest race on. **Keep one whose likeness is rising again** (`race_patience_rising`) gives it a chance after a dip:
  out of patience, it stays as long as each probe's smoothed likeness beats its previous probe's, and leaves at the
  first one that does not.
- **Drop the lowest after each round** (`race_drop_lowest`) off: nobody is cut for being behind; every contender trains
  all the steps unless the patience drop ends it (up to one full run each; Steps must be a multiple of the probe
  interval).

**How far behind the lowest must be:**

- **Smallest gap to drop** (`race_drop_margin`, 7.5 points, since 4.73.0): the lowest leaves only when its smoothed
  likeness is at least this far behind the round leader's.
  - Training noise alone put two identical racers up to 7 points apart in the middle of a test race, so a smaller gap says
    nothing about the settings. With more racers, equal ones spread further, so 7.5 is a floor.
  - A round too close to call drops nobody; after 3 such rounds in a row (`race_max_close_rounds`), or once it has trained
    all the steps, the lowest leaves anyway. A round in which another racer leaves starts that count again. The log says
    which.
  - The gap does not tell equal racers apart: of two identical ones, one still leaves after 3 close calls, logged as too
    close to call rather than as worse; raise the close-call limit to keep close racers longer, at the cost of their steps.
  - 0 drops the lowest however small the gap, which can cut a racer that is just as good.
- **Also drop only when the probe seeds agree** (`race_drop_confidence`, 0.9 is a good start; 0, the default, is off): an
  extra check on top of the gap.
  - Every racer is probed on the same seeds, so each seed compares two of them like for like; the lowest also needs its
    scores, seed by seed, to sit below the round leader's with that confidence, and the next round adds its seeds to the
    evidence.
  - The seeds all move together with training noise, so this check does not replace the gap.
  - The log says how sure each drop was. Use 2 or more probe seeds with it.

**Leaving the prompt:**

- **Drop one that leaves the prompt** (`race_drop_drift`, 0 = off; experimental, not with a relay): a share between 0
  and 1. A contender whose probe pictures stop showing what their prompts ask for (the prompt check's drift share at or
  above this value, see
  [Training options](RulzTrainer-Training-options#probe-prompt-presets-and-the-prompt-check)) for
  `race_drop_drift_probes` of its probes in a row (2 by default) leaves the race at the end of that round, after the
  warm-up, and cannot win afterwards. When every contender left is over the value, the least drifted one stays.

**Who wins.** With the patience drop or without dropping the lowest, the winner is the contender with the **highest score
at any point**, decided at the end:

- its best checkpoint becomes `<job>_best.safetensors` and its settings `<job>_winner.yaml`;
- the last one racing still trains to the end as `<job>.safetensors`; the log says when that is not the winner. Its best
  checkpoints stay in its own `<job>_<name>_best.safetensors` (since v2.35.1), so every configuration keeps a complete
  best file.

</details>

<details><summary>Seeds, self-training, FP4 and Keel as race rows</summary>

- **Seed** (`seed=7`): a race row may set its own. That contender starts from its own LoRA weights and sees its own image
  order and noise. Rows that differ only in seed are seed twins, the ingredients of a seed soup.
- **Self-training** can differ per racer too (`selftrain=true`, its round at that racer's own steps), but not with one
  racer per GPU.
- **The quantized layers' backward** is a race key too (`nvfp4_backward=fp4`, `int8_backward=int8`): one row with the
  faster FP4 backward beside the exact bf16 run, plus a bf16 row with its own seed for the seed spread, shows whether FP4
  keeps the likeness on your photos (it is about 9% faster per step on Krea 2 nvfp4 on an RTX 50 card).
- **The optimizer and every Keel setting** are race keys too (`optimizer=keel5`, `optimizer=keel5_fb`,
  `keel_band_weights=identity`, `keel_consensus=0`, `keel_consensus_mode=magnitude`, `keel_lookahead=true`,
  `keel_face_gain=1`, `keel_body_weight=1`). Keel against Automagic 5 and AdamW 8-bit, then its switches one at a time,
  then `keel5` against `keel5_fb`, shows which of them help the likeness on your photos; `docs/keel-optimizer.md` lists
  those races.

</details>

### The relay: keep the best seed at every probe

A relay race lets every racer continue from the round's winner, so the run keeps the best of several seeds as it goes.

<details><summary>More details</summary>

Instead of training whole runs on different seeds and comparing them afterwards, a **relay** (`race_follow`) keeps
the best seed as it goes. Turn on **Relay: everyone continues from the round's winner** (or press **Add seed racers**
with seeds such as `1-4`: one racer per seed, relay on). Then:

1. Every racer trains until the next probe with its own seed (its own image order and noise) and is probed.
2. The racer with the highest smoothed score wins the round.
3. Every other racer takes over the winner's LoRA: its weights, optimizer state, weight average and likeness history.
   It keeps its own settings and seed, so the next round tries a few different paths from the best LoRA so far.
4. After the last round, that round's winner is the run's LoRA (`<job>.safetensors`). The others are kept as
   `<job>_<name>_final.safetensors`, and the best checkpoint any of them reached is `<job>_best.safetensors`.

- **Cost:** nobody is dropped, so every racer trains all the steps: 4 seeds cost 4 runs' steps.
- **What may differ:** other settings too (learning rate, LoRA+, timesteps...), but not the LoRA's shape (rank, alpha,
  layers, adapter type). The relay does not run with one racer per GPU.
- **Luck:** probe scores are a little noisy, so part of each round's pick is luck; more seeds per probe make it steadier.
- The Monitor's race table shows which racer led the last round.

</details>

#### Picking the leader yourself (v3.12.0)

Instead of the highest score, you pick the round's winner by looking at the pictures.

<details><summary>More details</summary>

The highest score is not always the picture you like best. Turn on **Pick the leader yourself after each round**
(`race_pick`, under the relay switch) and the run waits at the end of every round instead:

1. Look at the round's probe images (Monitor > Images; each racer's images carry its name).
2. In the Monitor's race table, press **Continue from** on the racer you want. Everyone continues from that one's LoRA,
   as in step 3 above. The racer that scored highest is marked, and the log says which you picked.
3. In the last round your pick is the run's LoRA.

**Wait for the pick** (`race_pick_minutes`, default 30, `0` = no limit) bounds the wait. With no pick by then, or if
you press Stop while it waits, the highest score leads as usual. The GPUs sit idle while the run waits, and a rented
instance bills for that time, so keep the limit on for unattended runs.

</details>

## 4b. Seed soup

Averages two or three trainings of the same person into one LoRA, keeping the likeness and smoothing out each run's quirks.

<details><summary>More details</summary>

Two or three trainings of the same person each learn the likeness plus some quirks of their own. The **Seed soup**
section (Train tab) averages what they change in the model into one LoRA, so what they agree on stays and the quirks
fade: the "model soup" idea (Wortsman et al., 2022), untested here so far.

- List the LoRA files, one per line: different seeds, or a race's `_best` files. They must be LoRA, LoKr or LoHa files of
  the same model. Not OFT, BOFT, DoRA or GLoRA, which change the weights through the base weights and cannot be averaged
  from the files alone, and not the combined kinds (OFT + LoRA, LoRA + LoKr and so on). A LoCon file (one that also
  trains convolutions larger than 1 x 1) is refused too.
- **Average now** makes the plain average at once (`<job>_soup_plain.safetensors`).
- **Pick the soup with the probes when I press Start**: Start trains nothing; it scores each file with the likeness
  probes, then adds them best-first, keeping each only when the soup scores at least as well, at strengths 1.0, 1.15
  and 1.3 (an average of runs that disagree is a little weaker). The result is `<job>_soup.safetensors`, the scores
  are in `soup/soup.json`.
- **Rank** 32 keeps what the files share; 0 keeps the average exactly (LoRA files only).

</details>

## 4c. How noisy are the probes?

Measures how much of a probe score is luck, so you know whether a win by a few points means anything.

<details><summary>More details</summary>

A probe renders a few seeds and averages their scores, so part of every score is the seeds' luck. Before trusting a
race or a best checkpoint that won by a few points, measure that luck once per model:

- In the **Probe noise check** section (Train tab), list two finished LoRAs of one run, a middle checkpoint and the
  best one, switch on **Run the noise check when I press Start**, and press Start. Nothing trains.
- It renders the base model, then each file on 16 seeds (the same seeds for both), and writes `noise/noise.json`
  (the log has the summary):
  - how far one seed strays from a file's average;
  - how alike the two files score on the same seed;
  - how many probe seeds it takes to tell a 3, 5 or 8 point gap apart;
  - a **noise band** that fits your probe seeds (`suggested_noise_band`, for *Noise band* in the Likeness probes section).
- Every probe now also keeps each seed's own score in `likeness.jsonl`; `python -m rulztrainer.likeness_stats
  output/<job>` gives a rough version of the same numbers from any run probed with 2 or more seeds.
- The check also scores every face with the gold scorer (AdaFace, see 3) and reports its noise next to ArcFace's, with
  a noise band for runs where the gold face decides (`suggested_noise_band_gold`).

</details>

## 4d. Several people in one run (4.28.0)

In a LoRA Isolation run with two or more people, each person gets a likeness check of their own.

<details><summary>More details</summary>

It needs two or more people in an Isolation run and likeness probes on (`likeness_per_person`: `auto` by default, `off`
keeps one check over everyone's photos).

- The **Face ref** and **Body ref** photos you tick are split by which person's dataset folder holds them.
- Each person then has their own references, probe prompts, 0-100 scale, line on the Monitor's likeness graph and
  `<job>_best_<person>.safetensors`.
- The run's own best checkpoint, early stop and learning-rate control follow the weakest person.
- A bleed table shows how much each person's test pictures look like the others.

Some features are not available in this mode yet (the run stops at start and says so). The full list and the rules for
references and prompts are in
[One likeness check per person](RulzTrainer-Dataset-tools#one-likeness-check-per-person-4280).

</details>

## 5. Make the identity stick

Settings that help the LoRA learn the person rather than the background: more weight on the face and body, face close-ups, a smoothed copy of the LoRA, and the Keel optimizer.

<details><summary>More details</summary>

**Data and loss**

- **Region-weighted loss** puts more weight on the face, then the person, than the background. Since 2.44.1, changing
  a weight rebuilds the cached region maps on the next run; before, they kept the weights they were first built with.
- **Element boost** (`element_boost`, 4.32.0, off by default) weights the face and hair 9 times in 3-on / 1-off
  stretches; see [Element boost](RulzTrainer-Training-options#element-boost-4320).
- **Automatic face and bust crops** add close-ups of every image with a face.
- **Weight average (`lora_ema`)** makes checkpoints and probes use a smoothed copy of the LoRA.
- **Look warm-up** eases the dataset's look outliers in at a lower loss weight: see [Dataset tools](RulzTrainer-Dataset-tools).
- **LoRA Isolation** stops the look leaking onto other people: see [Dataset tools](RulzTrainer-Dataset-tools). Its effect
  on the subject's own likeness was unsettled on one small Krea 2 set (54.5 then 32.0 combined, about 31 plain), and it
  memorised a training photo's room on both seeds.

</details>

<details><summary>Adapters: OFT, DoRA, LoKr and the newer kinds</summary>

- **OFT** is the one confirmed likeness gain in RulZ AI Trainer's tests so far: 14 to 15 points over its own base rows on
  two seeds of one small Krea 2 set, on face and body. A later race on another set did not repeat it (42.8 against 42.4,
  one seed). Check its copy score.
- **DoRA** showed a small gap on one seed. See [Training options](RulzTrainer-Training-options) and the
  [results](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/docs/experimental-test-results.md).
- **LoKr** instead of a LoRA is Fizgig's best measured likeness setting (factor 8). In RulZ AI Trainer's tests so far a
  LoRA reached likeness much sooner, though LoKr showed some positives. LoKr 8 tied a plain LoRA on one seed of one small
  Krea 2 set. A FIBO 2.0 LoKr loads only back into RulZ AI Trainer.
- **What the Wizard recommends for a person:** OFT on Krea 2, LoKr at factor 4 on Ideogram 4 (from community reports, not
  compared in RulZ AI Trainer), a LoRA on every other model.
- **Newer adapter kinds** (opt-in): LoHa and GLoRA (4.52.0), DeLoRA (4.53.0), PSOFT (4.58.0) and HRA (4.60.0), and the
  EVA start for a LoRA (`lora_init: eva`, 4.54.0). None has a likeness measurement here yet; what each does is on
  [Training options](RulzTrainer-Training-options#adapter).

</details>

<details><summary>The Keel optimizer</summary>

- **Keel optimizer** (`optimizer: keel5`, 4.159.0) is Automagic 5 with identity mechanisms built in: a LoRA gauge
  preconditioner, a cautious mask, noise bands, a cross-photo consensus gate, a probe-gated lookahead and a face-token
  gain; see [Training options](RulzTrainer-Training-options). It has trained real LoRAs but has not been raced yet.
- **The first Keel** (`keel`, v2.22.0, on Automagic 4, removed in 4.159.0) repeated a face gain on two seeds of one small
  Krea 2 set, but not a body gain.
- **Keel (face + body)** (`optimizer: keel5_fb`; `keel_fb` since v2.23.0) is the same optimizer with the body treated as
  the face's equal: the photos' consensus vote counts each gradient by its size, so a full-body photo outweighs a face
  close-up on the body's weights, and the token gain adds a body share next to the face's (it needs person masks). With
  the gain off, the default, it differs from Keel by the vote alone. The first version tied `keel` on one seed of one set.

</details>

<details><summary>Trigger attention, identity and body alignment, identity loss</summary>

- **Trigger attention on the subject** (`attn_localize`) reads where the trigger word's attention lands inside the
  model and pulls it onto the person's silhouette and face box, binding the identity to the trigger rather than to
  the background or other people. In LoRA Isolation's side-by-side pictures it is pulled onto your subject's panel
  and off the stranger beside them. On one small Krea 2 set it sped up the start on two seeds, with little late gain.
- **Identity alignment** (`id_align`) teaches the face's tokens after one block to carry that photo's identity (its
  ArcFace embedding), through a small helper network that is thrown away. Feedback at every noise level.
- **Body alignment** (`body_align`) does the same for the build: the person's tokens outside the face are mapped
  onto the photo's DINOv2 body-window embedding (what the body probe scores). Only photos showing the neck to
  mid-thigh count.
- Both alignments are training-only (the LoRA file is the same). Neither showed a gain, on one seed of one small Krea 2
  set.

**Direct identity loss** (*Identity loss weight*, `id_loss_weight`, 0 = off) decodes the face of the model's predicted
picture on low-noise steps and pulls it toward a face reference. It needs face references.

- **Where:** in the Region-weighted loss section's folded *Experimental: identity loss* panel, with **Advanced** on.
- ***Backend*:** ArcFace, the probes' own face recognizer with the default *Face score model* (R100 is a close relative),
  so the face score can rise without a real gain; or FaceNet, which keeps the probe independent.
- **Tested:** at weight 0.2 it scored below a plain run, on one seed of one small Krea 2 set.

</details>

The README sections *Identity similarity*, *Likeness probes and controller* and *Configuration race* hold every option
and the measurements.
