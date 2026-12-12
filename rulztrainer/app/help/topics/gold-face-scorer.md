---
id: gold-face-scorer
title: Gold face scorer (AdaFace)
group: Train
families:
- all
settings:
- face_gold
- face_gold_select
replaces:
- Gold face scorer (AdaFace)
dropped:
- item: '''Likeness probes section'' placement'
  reason: classic layout only
summary: A second face recognizer that nothing trains on. It judges runs that train against the probes' own ArcFace, so a rising ArcFace score is not mistaken for a better likeness.
---
The probes judge the face with ArcFace. The reward stage, the identity loss on its arcface backend and identity alignment train against that same ArcFace, so they can raise its score without the face looking more like the person. The gold face scorer is a second recognizer that nothing trains on.

## How it works

**Gold face scorer** (`face_gold`, default `auto`) adds AdaFace (downloaded once) to every probe face. FaceNet was the choice before 3.14.0 and is still one. It scores the same faces against the same references on its own scale.

Values:

- `auto`: AdaFace, when the run trains against ArcFace (the reward stage, the identity loss on its arcface backend, identity alignment). Also used for the probe noise check.
- `off`
- `adaface`: always.
- `facenet`: always. It is refused when the identity loss trains on FaceNet (`id_loss_backend` facenet), because FaceNet is then no held-out judge: use `face_gold` adaface or `id_loss_backend` arcface.

**Best checkpoint, early stop and race follow it** (`face_gold_select`, on by default) makes its face score replace ArcFace's in the combined score that keeps the best checkpoint, stops early and ranks a race. The lr control and the face and body curriculum keep ArcFace. Off: it is only logged and drawn next to ArcFace.

## Reading it

The likeness chart (the classic UI's Monitor) draws it as a dashed "face (AdaFace)" or "face (FaceNet)" line. ArcFace pulling away from it is the warning sign. The reward stage logs a warning when ArcFace runs more than 10 points further ahead than when the stage began.

See [Reward fine-tuning](topic:reward-fine-tuning), [Trigger attention and identity alignment](topic:trigger-attention-identity-alignment) and [Likeness probes](topic:likeness-probes).
