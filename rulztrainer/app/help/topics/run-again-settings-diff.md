---
id: run-again-settings-diff
title: Run again, queue again and settings diff
group: Runs
families:
- all
settings:
- job_name
replaces:
- Previous runs (run history)
dropped:
- item: '''Open in Train tab'' and ''the buttons under the table'' wording'
  reason: the new UI places these on the run list and run page; the buttons keep their names
summary: 'Reuse a finished run''s settings: fill the Train page with them, queue the run again (also once per seed), or list only the settings that differ between runs.'
---
Every run's history file keeps all of the run's settings (since 4.13.0). Tick runs and use the buttons to reuse them.

## Run again

**Run again** (one run, on the Runs list or the run's page; **Open in Train tab** in the classic UI) fills the Train page with that run's settings under a free job name and takes you there.

- The notice has an Undo.
- It says how many settings an old run did not record. Those stay at their defaults, so check the model and dataset paths.

## Queue again

**Queue again** (one or more runs) adds each run to the queue again.

- Leave **Seeds** empty to keep each run's seed.
- Type `+1` to add one to each run's seed.
- Give a list such as `1-4` or `1, 3, 7` to queue every ticked run once per seed. Each is named `<job>_s<seed>` (from the **Job name**, `job_name`).
- Choose **This PC** or, when a Fleet is set up, **Fleet** (the first idle instance takes each run).
- When a run would upload files of this computer, files it sent for that run before, the list shows them with their sizes first. The run is queued only on **Upload and queue**.

A run whose settings were only partly recorded is not queued, and the notice says why.

Seeds with an **Experiment name** make an [experiment](topic:experiments).

## Runs from vast.ai

A vast.ai run's settings were written by the instance. So:

- A job name in them that is a path is refused.
- A network path (a shared folder of another computer) in any of its settings is refused when the run is queued again on This PC or opened in Train. Opening in Train leaves a network output folder or resume state out.
- A run of this computer's own is taken as it is.

## Compare settings

**Compare settings** (two to four runs) lists only the settings that differ, one column per run. Settings a run did not record are not compared.

See also [Run history](topic:previous-runs) and [Fleet](topic:fleet).
