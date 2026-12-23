---
id: optimizers-hull
title: Hull optimizer
group: Train
families:
- all
settings:
- hull_rho
- hull_regions
- hull_gain_body
- hull_betas
- hull_clip
- hull_damping
- hull_face_safe
- hull_factor_cap
- hull_gain_background
- hull_gain_max
- hull_ns_iters
- hull_retreat
- hull_ring_cells
- hull_safety_cap
- hull_state_dtype
replaces: []
dropped: []
summary: Hull moves each layer by a fixed share of its own weight per step. It is experimental and has not beaten AdamW 8-bit in tests.
---
`hull` is an experimental optimizer for character LoRAs. It is not self-tuning: each step moves a layer by a set share of that layer's own weight. Leave it alone unless you are testing it.

## Hull step

**Hull step** (`hull_rho`, default 0) is how far each step moves a layer, as a share of that layer's own weight. It is required: the default 0 is not a working value. Start at 0.0002. In races on one set it matched AdamW 8-bit, and 0.0001 scored clearly lower without copying less (`docs/keel-test-results.md`). 0.001 is too high: in a race on another set it broke down after 580 steps. Runs vary a lot, so watch the copy score. The learning-rate schedule acts on it. A resumed run takes the step you set now, not the saved one.

## Body regions

**Hull body regions** (`hull_regions`, `off` or `parts`) is experimental. In two races on one set it did not improve the body, so leave it off unless you are testing it. `parts` finds skin, hair and clothes in each photo and pushes the update harder on body skin and the body's outline. The face keeps its own share. It scans the photos once, turns torch.compile off, and refuses flip augmentation, region-weighted loss and data parallel.

**Hull body gain** (`hull_gain_body`, default 1.5, range 0.5 to 2) is how much harder body cells push the update. 1 changes nothing. It applies only with `parts`.

## Advanced values

These have no control in the classic UI; they are set in the config file. Their defaults:

| Key | Default | What it sets |
| --- | --- | --- |
| `hull_betas` | 0.9, 0.99 | momentum and second-moment decay rates |
| `hull_clip` | 5.0 | per-channel RMS clip, which replaces the gradient-norm clip |
| `hull_damping` | 1e-6 | damping of the Gram matrices, as a fraction of their mean eigenvalue |
| `hull_factor_cap` | 0.2 | the most a step moves a factor, as a share of its balanced norm |
| `hull_gain_max` | 2.0 | the largest region gain, and with it the safety cap |
| `hull_safety_cap` | 0 | the realised step's cap in steps of rho; 0 means 2 x the larger of 1 and `hull_gain_max` |
| `hull_ns_iters` | 30 | Newton-Schulz iterations per matrix root |
| `hull_state_dtype` | fp32 | the momentum's number format; bf16 is ignored with a warning |
| `hull_face_safe` | true | with `parts`: the gained excess cannot undo the face's part of a step |
| `hull_gain_background` | 1.0 | with `parts`: the background's gain, at most 1 (face, text, hair and clothing stay at 1) |
| `hull_retreat` | 0.5 | with `parts`: a tensor whose gains oppose its gradient for a probe interval has its excess multiplied by this; it never rises |
| `hull_ring_cells` | 1 | with `parts`: the silhouette ring's half width in 16 px cells |

## Things to know

- Hull ignores **Max grad norm** and **Weight decay**.
- In a race, Hull needs the gold face scorer set to `adaface` (or `facenet`) and the copy check `on`.
- Hull is refused on SDXL, LTX-2.3, LTX-2.5 and Wan 2.2 A14B.

See [Optimizers](topic:optimizers), [Gold face scorer](topic:gold-face-scorer) and [Copy check](topic:copy-check).
