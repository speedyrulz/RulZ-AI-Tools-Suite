---
id: fibo-2-0-edit-training
title: FIBO 2.0 edit training (since 4.22.0)
group: Models
families:
- fibo-2-0
settings:
- dataset_dir
- resolution_step_up
- isolation
- region_weights
- attn_localize
- training_maps
- training_maps_images
- probe_async
- sample_async
- remote_render
replaces:
- FIBO 2.0 (Bria) / Edit training (since 4.22.0)
dropped: []
summary: Train an edit LoRA for FIBO 2.0 from target pictures, before pictures in a control folder, and an instruction per picture. Not yet tested on the real model.
---
Edit training teaches FIBO 2.0 an edit from pairs of pictures. Use it when you have a before picture, an after picture and a short instruction for each pair. Not yet tested on the real model. Basics for the model are in [FIBO 2.0](topic:fibo-2-0).

## Dataset layout

- The target (after) picture goes in the dataset folder: `dataset/photo.png`.
- Its before picture goes in a control folder with the same relative path and file stem: `dataset/control/photo.png`. Any image extension works.
- The edit instruction goes in `photo.txt`. A `.json` caption with `edit_instruction` also works.
- A plain `.txt` gets the trigger word in front. A JSON `edit_instruction` is kept as written, with the trigger before it.

Set **Control folder** on the dataset row (usually `control`). It must be a subfolder of the dataset: absolute paths and paths outside it are refused. Without it, pictures in `control/` train as ordinary pictures.

Each training picture needs one control picture. The control picture is cropped to the training picture's size, so pairs should share an aspect ratio. The instruction is encoded together with the control picture, as ComfyUI's **TextEncodeFibo2** does with one image.

## Samples and probes

Likeness probes are off. Samples also render the first 3 pairs as `edit_<stem>_step<step>_<n>.png`, shown as numbered prompts on the run's page in Runs.

## What edit runs refuse

Edit runs refuse these:

- races, full fine-tune, identity loss, region-weighted loss ([region weights](setting:region_weights)), region sweeps and held-out images
- training maps ([training maps](setting:training_maps)), [LoRA Isolation](setting:isolation) and video
- trigger-word attention localizing ([attn_localize](setting:attn_localize)), reward steps and self-training
- [resolution step-up](setting:resolution_step_up)
- sample or probe rendering on a second GPU ([sample_async](setting:sample_async), [probe_async](setting:probe_async))

[Remote render](setting:remote_render) and parallel jobs on data-parallel runs are switched off with a log line.

## Checking a run

Queue the check with:

`python -m rulztrainer.checkrun queue --config base.yaml --only fibo2_edit --tag <tag>`

After training, run this on the machine holding the job to compare right and shuffled controls:

`python -m rulztrainer.checkrun edit-check <tag>`

## Using the LoRA

Load the LoRA in diffusers' `BriaFibo2Pipeline` on Fibo-2.0-dev or Edit Turbo, passing the control picture as the image to edit. FIBO LoRAs do not load in ComfyUI.
