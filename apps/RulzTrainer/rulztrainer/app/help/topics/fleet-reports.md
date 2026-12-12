---
id: fleet-reports
title: Fleet reports, compare and remove
group: vast.ai
families:
- all
settings: []
replaces:
- 'Fleet: several vast.ai instances'
dropped:
- item: The queue, downloads, watches, daemon and instance-controls paragraphs
  reason: they are in the topic Fleet (same replaces)
- item: '''Under Past runs'' as a tab placement'
  reason: classic layout
summary: Run reports (a summary picture and a PDF), the region watch on a downloaded run, removing runs from the list, and comparing past runs.
---
These are the Fleet jobs that work on runs you already have. See [Fleet](topic:fleet) for the queue, downloads and watches.

## Run report

Click **Run report** on an instance's card (its running run, else its newest). You can also use it in one run's details, or under Past runs for every ticked run. The details button reports only the run shown.

For each run, the page:

1. Downloads what the run's folder lacks: logs and settings always, probe images when there are none, training maps when the run had them.
2. Writes a summary picture and a PDF into the run's folder under `report/`.
3. Downloads them to this browser.

A run whose instance is gone gets a report from the files already on this computer, and the notice says what was missing. Several ticked runs are done one after another.

## Region watch

For a run whose logs are downloaded, the run's details and a running instance's card (a collapsible **Region watch**) show the same region watch, sweep and block audit lines and charts as a local run's page. Nothing shows for a run that had none, or whose logs are not downloaded yet.

## Remove

Tick runs under Past runs and click **Remove**. In one run's details, use **Remove and delete files**.

- The runs drop from the list.
- Their downloaded files on this computer move to the Recycle Bin, after a confirmation.
- Nothing on the instance is touched.
- A run that is still going or being downloaded is skipped.

## Compare

Tick two or more runs under Past runs and click **Compare**.

- Their face, body and combined likeness and their loss are drawn together, one line per run. **Compare on one scale** rescores them the way Previous Runs does.
- Their downloaded probe images are shown side by side at a step you pick. Tick two images to see them large.
- A run whose probe images are not downloaded says so. Use the cloud icon on its row to download them.
