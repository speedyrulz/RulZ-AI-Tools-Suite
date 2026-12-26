---
id: fleet
title: 'Fleet: several vast.ai instances'
group: vast.ai
families:
- all
settings: []
replaces:
- 'Fleet: several vast.ai instances'
dropped:
- item: '''The Fleet tab'' as a place and ''the Train tab, Past runs, Rent GPUs tab'' names'
  reason: classic layout; shown under GPUs and Runs in the new UI
- item: Setting keys dataset_dir and training_maps that the pack attached to this section
  reason: the section only mentions a local dataset folder and training maps in passing
- item: Run report, Region watch, Remove and Compare paragraphs
  reason: moved to the topic Fleet reports, compare and remove (same replaces)
summary: Fleet shows every vast.ai instance on one page over ssh, queues runs onto free instances, downloads files by rule, and watches numbers.
---
Fleet shows every vast.ai instance you have running on one page, over ssh. Use it when you run more than one rental. For a single instance see [Training on vast.ai](topic:vast-ai). Reports, comparing and removing runs are in [Fleet reports, compare and remove](topic:fleet-reports).

Fleet runs on your own computer, not on an instance. It needs the `vastai` CLI with your API key, and your ssh key on your vast.ai account. **Find instances** asks vast.ai which are running.

Each instance's card shows its run, progress, loss, time left, cost so far, the last likeness probe and a small chart.

## Fleet queue

A run added here goes to the first instance with nothing running and nothing waiting. An instance that finishes takes the next one.

The settings come from the Train page, a config file or a past run. A local dataset folder can be sent first.

**Split a race over the instances** deals a race's configurations over the instances, one part each. The parts are compared by best likeness under Past runs. A relay cannot be split.

### Files that are uploaded

These files of this computer are uploaded to the instance when the run starts, after you confirm the list of paths and sizes:

- Model and reference files named in the Train settings, in a config file, or typed under **Changes**: a sampling LoRA, a turbo LoRA, a model file.
- Those settings' regularisation folder.

Rules:

- A file the instance already has is not sent again.
- A file changed since you queued the run is refused.
- A past run's settings were written by the instance. They never upload files of this computer, and nothing in them is looked up here. A path with a drive letter in them is refused: pick the file on the Train page, or type it under Changes. Any other path is the instance's own.
- A file this computer sent for that run before goes along again only when you confirm the list. That applies here and under Queue again on the Fleet. A continue never takes one along.
- A drive, the home folder, or a folder holding it is never uploaded.
- A network path (a file on a shared folder of another computer) is refused without being looked up. Copy the file to this computer first.
- Relative paths are read on the instance.

## Automatic downloads

Logs, probe images, sample images, training maps, the best LoRA and every LoRA each have their own rule: **never**, **when the run ends**, or **while it runs**.

**Save to** beside a rule picks where the files go: **This PC**, **Google Drive**, or **Both**. Logs and probe images always stay on this PC. Drive has to be connected first: see [Fleet downloads to Google Drive](topic:google-drive).

A run that had already finished when Fleet first saw it is downloaded by the same rules. For example, you opened RulZ AI Trainer after it ended.

To fetch files by hand, click **Download files** on an instance's card, or the cloud icon on a row of Past runs. Pick the kinds, then click **Download**. Only files not already on this computer are fetched.

The **Downloads** strip shows each download as it goes (files, megabytes, speed, time left), and for a few seconds after it ends. **Open downloads folder** shows the folder the files go to. **Open folder** in a run's details shows that run's own folder. Both open on the computer that runs this WebUI.

## Watches and past runs

**Watches** raise an event when a number goes above or below a value, such as loss, a probe score or free disk.

**Past runs** keeps every run the fleet has seen, also after its instance is gone.

## When the WebUI is closed

The WebUI does the looking while it runs. When it is closed, run `python scripts/vast/rulz_fleet.py daemon` instead. Without it nothing moves the queue, downloads files or checks the watches. The same file is the command line for all of this: `rulz_fleet.py --help`.

Nothing in Fleet rents or destroys an instance. The GPUs rent flow does that. Rebooting one can kill its run.

## An instance's own controls

- **Open WebUI** on its card opens that instance's RulZ AI Trainer page in a new tab. You are signed in through vast.ai's Instance Portal (the same token as vast.ai's Open button).
- The **⋮** menu has:
  - **Update RulZ AI Trainer…**: shows the installed and the newest version first, then updates the code (and the requirements when they changed) and restarts its WebUI. It waits while a run is going.
  - **Reboot the instance…**: has vast.ai stop and start its container. The disk is kept. A run going there is killed, and the dialog says so first.
  - **Favorite this machine…** and **Ignore this machine…**: put the machine the instance runs on in the shared list of favorite and ignored vast.ai machines (the same list as the GPUs rent flow), or take it off again. The instance keeps running, billing and taking queued runs. The card's title says **Favorite machine** or **Machine ignored**.
