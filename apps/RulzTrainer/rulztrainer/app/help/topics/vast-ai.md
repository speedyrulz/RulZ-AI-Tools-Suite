---
id: vast-ai
title: Training on vast.ai from your own computer
group: vast.ai
families:
- all
settings:
- datasets
replaces:
- Training on vast.ai (from your own computer)
dropped:
- item: '''The Rent GPUs tab'' and ''the chip at the top right'' as places'
  reason: classic layout; renamed to GPUs and described by what they show
- item: '''Beside the buttons on Train, Dataset and Monitor, and on the Wizard''s last page'' for Run on'
  reason: classic layout
- item: Setting key datasets that the pack attached to this section
  reason: the section only mentions uploading datasets
summary: Rent a vast.ai GPU, watch the credit and the spend, and send a run to an instance with Run on and Send to vast.ai.
---
vast.ai rents GPUs by the hour. RulZ AI Trainer, running on your own computer, can show your credit and instances, rent a GPU, and send a run to it. Use this page to set that up. For what happens on the instance, see [On a rented GPU](topic:vast-ai-instance). For several instances at once, see [Fleet](topic:fleet).

## Your API key

The **GPUs** place shows your vast.ai credit and how long it lasts at what bills now. It lists your instances, with **Start**, **Stop** and **Destroy**, each after a question that says what it costs or what is lost. It also offers every filter of vast.ai's own search page.

It needs your API key. Make one at https://cloud.vast.ai/manage-keys/ and set it once on this PC: paste it in **Settings > Keys**, or run `vastai set api-key <your key>`. It is kept on this PC and never shown again.

## Renting

**Search** and Enter only look. A rent happens only when you press the red button of the rent dialog, which shows the price.

- On-demand and interruptible offers can be rented. An interruptible run can be paused when someone bids more.
- Reserved offers link to vast.ai.
- The **Credit** line in the left rail shows the credit and the time left while anything bills. Traffic is not included. In the classic UI it is the credit chip, which turns amber under 6 hours and red under 1; hover over it for the split.

## Spend (since 4.20.0)

The **Spend** card shows what your rentals cost today, over the last 7 days and the last 30, per instance and per run. It shows the idle time and the stopped disks apart, for example "4.2 h idle this week cost $3.10".

- While this page is open it notes your account once a minute. That gives an estimate: price per hour times time.
- The **Billed** column is vast.ai's own charges, traffic included and up to 15 minutes old. It is used whenever vast.ai answers.
- Time while the page was closed is not in the estimate. The credit drop shown beside it covers that time.
- Set a daily budget, or a number of hours the credit must last, and Notifications tells you once when it is passed. The budget message comes once a day. The credit message comes once each time the credit drops under.
- A run's cost on vast.ai shows in its **Where** column in the runs list.

## Run on: send a run to an instance

**Run on** switches the red button to **Send to vast.ai**. Pick a running instance, start a stopped one or rent a new one. Then choose what goes up.

- Datasets are uploaded.
- For each model file that is only on this PC, pick one of:
  - **Upload to the instance**.
  - **Via a Hugging Face bucket**: a private bucket of yours; the instance downloads from it.
  - **Use the standard file**.

### After the run

Choose what happens to the instance:

- **Stopped** (the default): the GPU stops billing and the disk stays.
- **Destroyed**: only an instance this app rented, and only when every file is downloaded here.
- **Left running**.

A send's steps, its countdown with **Keep running** and **Retry** are in Fleet. The send goes on when you close the dialog. A safety stop on the instance stops it if this computer is off.
