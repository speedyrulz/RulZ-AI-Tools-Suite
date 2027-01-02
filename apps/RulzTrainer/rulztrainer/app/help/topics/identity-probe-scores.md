---
id: identity-probe-scores
title: Identity probe scores (face, body, normalizing)
group: Train
families:
- all
settings:
- body_score
- likeness_normalize
- probe_floor_seeds
replaces:
- Identity training (character LoRAs)
dropped:
- item: '''the Monitor and Samples tab show only these'''
  reason: classic tab names; described as the charts and sample pictures
summary: How the face score (ArcFace) and the body score (DINOv2, anchored, proportions, SMPL-X) are made, and how normalizing maps them to 0 for a stranger and 100 for a typical reference.
---
The likeness probes score each picture for face and for body. These scores drive the combined score, best checkpoint, early stop, curriculum and race decisions. This topic explains what each score measures. Setup of the probes is in [Likeness probes](topic:likeness-probes).

## Face score

The face score is ArcFace's best match against the references. A stranger scores about 10-25. The references against each other score about 60-80.

## Body score

The **Body score** setting (`body_score`, Identity similarity section) chooses the method.

**Default.** A DINOv2 embedding of the body from the neck to mid-thigh, turned upright, cut out from the background and without the head (the face score covers that). The score is the best match against the reference photos that show the same part of the body (three-quarter or full-length shots; close-ups are left out). Build, skin, hair and clothing count, so vary the outfits among the references.

**anchored.** Takes the same window with its colour grade, exposure and sharpness normalised away and embeds it with SigLIP 2 and DINOv2. It scores how far the picture has moved from the base model's people toward the references: 0 = the base model, 100 = the references' mean. The base model's people are the step-0 probe's body renders (8 seeds).

- On a five-run comparison it told trained samples from the base model's in 96% of pairs. The best match ranked the person's own photos below the base model's.
- A probe in one outfit and scene stays well below 100, so compare runs with each other.

**proportions.** The older skeleton-ratio match. Every human scores about 80 and the references about 90-96. It shifts with pose and camera angle.

**proportions 3D.** Measures bone-length ratios in 3D (the same bent or straight) plus waist, hip and thigh widths where the person stands facing the camera.

**SMPL-X body shape.** Fits the SMPL-X body model with NLF and measures it in its T-pose: bust, waist, hip and thigh girths, limb lengths, over the height. SMPL-X needs NLF's file, downloaded by hand (noncommercial license): `nlf_l_multi_0.3.2.patch6.torchscript` from github.com/isarandi/nlf/releases into `models/nlf/`.

Neither proportions 3D nor SMPL-X counts clothing or skin.

## Normalizing

With **Normalize face and body scores** (`likeness_normalize`, default on) each score is first mapped to a scale:

- 0 = a stranger's score. This is the step-0 probe, rendered with *Step-0 seeds* seeds, so keep *Probe at step 0 (baseline)* on.
- 100 = what a typical reference scores against the others (the median of each one's best match; faces cut off by the frame are left out).

The result is capped at 100: matching the references better than a typical one of them is no more likeness.

The combined score, best checkpoint, early stop, curriculum and race decisions use these normalized scores. The charts and sample pictures show only these; probe images carry their overall, face and body score. In a [race](topic:configuration-race) the same generation of every configuration sits side by side in one row.

See [Identity training](topic:identity-training) for the recipe and [Score sample folders](topic:score-sample-folders) for scoring pictures from other trainers.
