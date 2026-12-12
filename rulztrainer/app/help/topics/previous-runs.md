---
id: previous-runs
title: Run history and the likeness charts
group: Runs
families:
- all
settings:
- job_name
- output_dir
replaces:
- Previous runs (run history)
dropped:
- item: '''The Previous Runs tab'' and ''the table''s'' layout wording, ''below the charts'' placement'
  reason: classic layout only; the topic names the features instead
- item: '''Experiments section, above Saved files'' and ''Your votes, below Experiments'' placement'
  reason: classic layout only
- item: Setting keys the pack attached to this section (learning_rate, body_score, region_steer_strength, reward_lr, probe_seed, likeness_curriculum_strength, training_maps_images)
  reason: they appear only as table columns or in unrelated sentences
summary: Every run with likeness scores keeps a small history file, so runs can be overlaid and compared after the job folder is reused. This topic covers the history, the charts and importing old runs.
---
The run history keeps the likeness scores of every run, like TensorBoard does, so runs can be compared after a job folder has been reused. Use it to overlay runs, rename them or remove them from the list. Runs and Compare are the places that show it.

## What is kept

A run with likeness scores writes one small file in `output/_history/` while it trains (a crash keeps what was saved) and again when it ends. The file holds what the run's two likeness charts plot, on the run's normalized scale:

- The **mean face and mean body** score of the sample images at each sampling step (Identity similarity).
- The smoothed **face, body and combined** score at each probe (Likeness probes and controller).

The run's settings are kept in the same file (since 4.13.0). Runs from before the history existed are imported from their job folders when the list first loads, or with *Import old runs*. See [Likeness probes](topic:likeness-probes) for how the scores are made.

The history folder is under the **Output folder** ([`output_dir`](setting:output_dir), default `output`). The **Job name** ([`job_name`](setting:job_name), default `my_lora`) names the run's folder and its LoRA file, `<job name>.safetensors`.

## Overlaying runs

Tick any number of runs in the table to overlay them. The table shows name, start, state, steps, adapter, learning rate, last score and best score.

- One colour per run, with one legend entry each.
- Solid lines are the face score, dashed lines the body score, thick lines the combined score. Chips switch each of the three on or off.
- A run that is still training updates live.
- *Rename* gives a run a name of your own.
- *Remove from history* deletes that run's history file only, never the job folder. It also deletes the run's kept probe images.

## Importing old runs

*Import old runs* reads runs the history does not yet have from their job folders.

- Settings: runs saved before 4.13.0 get theirs while their job folder still holds that run. vast.ai runs get theirs from the `config.yaml` the Fleet downloaded. A run whose settings were never kept has only part of them.
- Probe images: runs saved before v2.4.0 get theirs while their job folder still holds that same run. See [Comparing probe images](topic:run-probe-images).

## Related topics

- [Comparing probe images](topic:run-probe-images)
- [Run again and settings diff](topic:run-again-settings-diff)
- [Experiments](topic:experiments)
- [Blind compare and your votes](topic:blind-compare)
- [Score sample folders](topic:score-sample-folders)
