---
id: vast-ai-instance
title: On a rented GPU (vast.ai)
group: vast.ai
families:
- all
settings: []
replaces:
- On a rented GPU (vast.ai)
dropped:
- item: '''The chip at the top right'', ''the Monitor''s Disk tile'', ''Monitor > Log & files'', ''Monitor''s Queue section'' and ''Dataset tab'' as places'
  reason: classic layout. They are described by what they show or do
- item: Setting key datasets that the pack attached to this section
  reason: the section only mentions datasets uploading
summary: 'What to watch when you work on a vast.ai instance: disk space, stopping the instance when runs are done, the model download, files, and reconnecting.'
---
When you open RulZ AI Trainer on a vast.ai instance, a few things work differently. This page lists them.

## Disk

A rental's disk has a fixed size. A save that does not fit ends the run.

- The **Disk** line in the left rail (the disk chip in the classic UI) and the Disk tile show what is free.
- A banner warns when less than 15 GB is free.
- Download what you want to keep, then remove old runs. Download from the run's **Files**, or from the run list's saved files.

## Stop the instance when the runs are done

An instance bills while it sits idle. On an instance, switch on **Stop the instance when the runs are done** under **Settings** > **This vast.ai instance** (in the classic UI: **Stop this vast.ai instance when the runs are done**, in the Monitor's Queue section).

- Three minutes after the last run ends (finished, stopped or failed) with nothing left in the queue, the instance stops itself.
- The GPU's billing ends. The disk and its storage charge stay. **Start** on vast.ai brings the instance back with every file.
- The run strip counts the three minutes down.
- Switching it off, or starting a run, cancels the countdown. **Kill** switches it off.
- Runs waiting in a paused queue keep the instance running.
- A LoRA test or a **Score sample folders** run keeps it running too. The three minutes start when it ends.
- **Stop the instance now**, beside the switch, does the same at once. It asks first: a run going now ends without a final save.
- If the stop fails, it is tried again after 1, 2, 5 and 10 minutes, then every 10 minutes. The instance goes on billing until one works. You are told once, if a notification channel has **A vast.ai instance could not stop itself after its runs** ticked. You can also stop it on vast.ai.

It uses the key vast.ai gives every instance for itself, which can start, stop and destroy that instance only. Nothing here can rent or destroy anything.

## Model download

While the first-boot download of your model bucket is still going, the page says so and how much has arrived.

## Files

- **Browse** buttons open a browser of the instance's files.
- Datasets upload from the Datasets place.
- Every download button hands the file to your browser.

## Connection

The page reconnects by itself after a dropped connection. A run does not depend on the page being open, and neither do the queue and the stop switch.

See also [Training on vast.ai](topic:vast-ai) and [Fleet](topic:fleet).
