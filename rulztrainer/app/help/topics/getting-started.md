---
id: getting-started
title: Finding your way around
group: Getting started
families:
- all
settings: []
replaces:
- Finding your way around
dropped:
- item: Red marks the main action and whatever is switched on; other buttons are plain text with a red icon
  reason: classic UI styling
- item: The classic Monitor's four views (Overview, Images, Details, Log & files) and the run strip under the tabs
  reason: classic layout. Their content is listed under 'In the classic UI' and in the Runs page's own views
- item: Setting key training_maps that the pack attached to this section
  reason: the section only names the Training maps tab, it does not explain the setting
summary: The five places of RulZ AI Trainer (Train, Runs, Compare, Datasets, GPUs), Guided versus All settings, Settings and Help, search with Ctrl+K, and the classic UI.
---
RulZ AI Trainer sets up a run, watches it, and helps you judge the result. This page says where each job lives. Read it first if the new UI is unfamiliar.

## The five places

- **Train**: set a run up. You work either in **Guided** (a short path of steps that fills in the basics) or in **All settings** (every setting). A summary panel shows what the run will do and has **Start** and **Add to queue**.
- **Runs**: the list of runs, and the queue. Each run has its own page with **Charts**, **Training maps**, **Log**, **Files** and **Settings**.
- **Compare**: runs side by side, pictures, blind compare, **Test LoRAs** and **Pick this file**.
- **Datasets**: your picture folders. See [Datasets](topic:datasets).
- **GPUs**: this PC and your vast.ai instances, and **Fleet**. See [Training on vast.ai](topic:vast-ai) and [Fleet](topic:fleet).

Two more things sit beside them:

- **Settings** (the gear): notifications, what happens when the queue ends, keeping this PC awake (on Windows), the automatic LoRA test when a run ends, the warning when a GPU is already in use, the ComfyUI folder, the Previous Runs folder and **Keys**.
- **Help**: this panel. Every setting has an info button that opens its full explanation.

## Guided or All settings

**Guided** is for a first run. It fills in the basics for you, including recommendations from your GPUs and photos, and asks only what you must decide. See [Guided setup](topic:wizard).

**All settings** shows every setting. Both edit the same settings, so you can switch between them at any time.

## Search

Press **Ctrl+K** to search. Use it to find a setting, a help topic or a place.

## Where the classic names went

| Classic UI | New UI |
| --- | --- |
| Train tab, Wizard | Train (Guided takes the Wizard's place) |
| Monitor | Runs, on a run's page |
| Previous Runs | Runs and Compare |
| Test LoRAs | Compare > Test LoRAs |
| Rent GPUs, Fleet, vast.ai tabs | GPUs |
| Dataset tab | Datasets |
| Help tab | Help |

## The classic UI still exists

The app opens in the new UI since 5.0.0. The classic UI is still there: pick **Open the classic UI** in the gear menu, or go to `/classic`. **Back to the new UI** in its header brings you back. Its tabs follow the work in three groups: **Wizard, Train, Dataset** set a run up; **Monitor, Samples, Training maps, Previous Runs, Test LoRAs** watch it and look back; **Help** is the manual.

Things the classic UI shows on every tab:

- A **run strip** under the tabs: what the trainer is doing, the job, the step, a progress bar, the time left and the number of queued runs. Click it to open the Monitor. The browser tab's title carries the progress too, so a tab in the background still tells you how far the run is.
- A chip at the top right with free disk space: amber under 15 GB, red under 5 GB. On a vast.ai rental it also says vast.ai, and hovering over it shows the instance number.
- In the Monitor, **Start training** is greyed out while a run is on, and **Stop** and **Kill** are greyed out while none is.

The classic Monitor shows one view at a time: **Overview** (GPUs, disk and memory, the queue, the race, the likeness chart and the loss), **Images** (the probe images and your samples, a race's configurations side by side), **Details** (identity similarity of the samples, gradient norm, per-image loss watch and region watch with the region sweeps' charts, each when the run has it) and **Log & files** (the downloads and `train.log`). The numbers above the views stay put.
