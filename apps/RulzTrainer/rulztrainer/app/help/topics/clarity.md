---
id: clarity
title: Clarity
group: Runs
families:
- all
settings: []
replaces: []
dropped: []
summary: Clarity measures how crisp the probe pictures are. It is logged and shown beside the likeness, flags a softer checkpoint, and decides nothing.
---
Clarity is a number for how crisp a probe picture is: the fine detail left in it, compared with its overall contrast. Higher is crisper. It is not a likeness score: a picture can look very like the person and still be soft.

## Where it shows

- **Run page, Charts:** a Clarity chart under the likeness chart, with the face and body lines. The dashed flat line is the step-0 picture, before any training (no LoRA).
- **Run page, Overview:** the "Clarity face / body" card with the latest values.
- **Per-person table, race table and probe pictures:** the same numbers; a picture shows its own clarity in its caption.
- **[Compare](topic:previous-runs):** a Clarity chart for face and one for body, for every compared run.
- Missing numbers show "-": old runs and old rentals have none.

## The Softer marker

A checkpoint is marked **Softer** when its clarity is more than 30% below the crispest checkpoint measured at the same picture size (under 0.70 times the best). Step 0 is never marked and never counts as the crispest: it is the base model without the LoRA, shown as the dashed line. Picture sizes within 5% of each other count as the same size. Identical runs differ by up to about 20%, so a drop of 30% is above that noise. In Compare the same rule compares the runs at each step; steps whose pictures were measured at different sizes are marked "Not comparable (different picture size)".

Nothing is dropped, stopped or chosen because of clarity: it is only logged and shown.

## Measure clarity

A finished run on this PC that has probe pictures but no clarity numbers has a **Measure clarity** button (on the Charts page, and in Compare for each run). It measures the probe pictures still on disk and writes the numbers next to the run; the run's own records are not changed. The result says how many pictures it measured over how many probe steps, and how many were no longer on disk. Measuring again never loses a number: a picture deleted since the last measure keeps its value. It works for runs trained on this PC and for vast.ai runs downloaded to it; it is not offered for a running run, a run still on a vast.ai instance, or one configuration of a race (measure the race itself).

## Limits

- The 30% rule rests on one real pair of runs (blocks 6-13 against all blocks) and six pairs of identical runs. Treat it as a hint to look at the pictures, not as a verdict.
- A video is measured on the still picture that was selected for the probe.
