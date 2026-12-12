---
id: run-probe-images
title: Comparing probe images side by side
group: Compare
families:
- all
settings:
- training_maps_images
replaces:
- Previous runs (run history)
dropped:
- item: '''Probe images (below the charts)'' placement'
  reason: classic layout only
- item: Setting key training_maps_images
  reason: the pack matched it to this section by mistake (it is the Training maps setting)
summary: Puts the likeness probes of several runs side by side, by test picture, with their face, body and combined scores. Any two images can be opened large next to each other.
---
Probe images lay the kept likeness probes of the ticked runs side by side. Use them to see what a score means and to judge two runs by eye. They live in Compare.

## Reading the grid

Pick **Face** or **Body** and a probe step; the arrows step through the probes.

- Images are grouped by test picture (*Face probe 1* and so on).
- Under each test picture are the runs, or each configuration of a [race](topic:configuration-race), side by side, each with its face, body and combined scores.
- A run probed on another interval shows its latest probe before the chosen step, marked.
- Click an image to see it full size. The arrows step through the shown images.

## Two images side by side

Tick the box in the corner of any two images (any run, any step) to open them large next to each other with their scores. *Compare* opens them again, *Clear* starts over.

## When the probes are not the same test

If the ticked runs used different probe settings (prompts, seed, size, steps, guidance, turbo LoRA or resolutions), a note says which. Their probes are then not the same test, so do not compare the scores directly.

## Where the images are kept

The images are kept with the run, as small JPEG copies in `output/_history/<run id>/`. A later run with the same job name does not replace them. *Remove from history* deletes them too. Runs saved before v2.4.0 get theirs from *Import old runs* while their job folder still holds that same run (see [Run history](topic:previous-runs)).

For votes on unlabelled pairs of these images, see [Blind compare](topic:blind-compare).
