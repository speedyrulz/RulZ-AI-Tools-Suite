---
id: trigger-attention-identity-alignment
title: Trigger attention and identity alignment
group: Train
families:
- all
settings:
- attn_localize
- attn_localize_layers
- attn_localize_weight
- id_align
- id_align_layer
- id_align_weight
replaces:
- Trigger attention and identity alignment
dropped:
- item: '''Train tab, Region-weighted loss section'' and ''Wizard''s experimental extras'' placement'
  reason: classic layout only
summary: Two experimental training-only losses. One keeps the trigger word's attention on the person; the other teaches the face tokens to carry the photo's identity.
---
Both are experimental losses that are used only while training. The LoRA file is the same either way. They are not available on SDXL, LTX-2.3, LTX-2.5 or Wan 2.2 A14B, which do not give the trainer their attention layout.

On one small Krea 2 set, trigger attention sped up the start with little late gain, and identity alignment showed no gain. To find out whether they help your person, race them (see [Configuration race](topic:configuration-race)).

## Keep the trigger's attention on the subject

**Keep the trigger's attention on the subject** (`attn_localize`, off) needs a trigger word. In a few attention layers it reads, inside the model, how much of each image token's attention to the caption goes to the trigger word. It adds a penalty on the part of that map outside the person (the region maps' person mask and face box). The aim is to bind the trigger to the person and not to the background or other people. No result is guaranteed.

- **Blocks** (`attn_localize_layers`, empty = auto): comma-separated block numbers to read it in, such as `14,21`. Auto picks a third and half of the depth. FIBO 2.0 reads it in its injection blocks.
- **Weight** (`attn_localize_weight`, default 0.05): how strongly the penalty counts.

## Align the face tokens with the photo's identity

**Align the face tokens with the photo's identity** (`id_align`, off) is identity feature alignment, REPA pointed at identity. After one block, the image tokens inside the face box are averaged and a small helper network (a projector) maps them onto that photo's ArcFace embedding. This gives identity feedback at every noise level, without the identity loss's decode. The projector is thrown away and not saved.

- **Block** (`id_align_layer`, -1 = auto): the block whose output is aligned, also for the body. Auto picks a third of the depth.
- **Weight** (`id_align_weight`, default 0.05): how strongly the alignment counts.

Because the probes judge the face with the same ArcFace, a rising ArcFace score is not proof of a better likeness. See [Gold face scorer](topic:gold-face-scorer).
