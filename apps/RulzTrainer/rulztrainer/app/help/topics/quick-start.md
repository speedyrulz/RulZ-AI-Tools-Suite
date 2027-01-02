---
id: quick-start
title: Quick start
group: Getting started
families:
- all
settings:
- datasets
- trigger_word
- job_name
replaces:
- Quick start
dropped:
- item: '''The bar at the bottom of the Train and Monitor tabs'' placement of Start training'
  reason: classic layout; the new UI has Start and Add to queue in the Train summary panel
- item: The Monitor's 'Queue section' as the home of reorder/pause/notifications
  reason: reworded to Runs and Settings, my reading of the brief's place map (not confirmed in the new UI)
summary: 'The shortest path to a first LoRA: make a dataset, pick a model, start the run, then find the queue, notifications and the output files.'
---
This is the shortest path to a first LoRA. Follow the four steps. Use [Guided setup](topic:wizard) instead if you want the basics chosen for you.

## 1. Make a dataset

In **Datasets**, use **Create dataset**, open it and upload images with same-name `.txt` captions. You can also copy a folder that is on the machine running RulZ AI Trainer. Then tick one or more datasets for training. The trigger word is added according to the model family. See [Datasets](topic:datasets) and [Trigger word](setting:trigger_word).

## 2. Pick the model

The form starts on MOSS-Image. Other families use their own diffusion model, text encoder and VAE files. See [Model files](topic:model-files).

## 3. Start

Press **Start**. The first run caches VAE latents and text embeddings. The text encoder is loaded once for caching and unloaded before the diffusion model is loaded.

**Add to queue** instead starts the run after the current one, and any queued before it, is done. In **Runs** you can reorder, remove, pause and resume the waiting runs.

- **Kill** pauses the queue when runs are waiting.
- **Stop and save** (**Stop** in the classic UI) saves after the current step and goes on to the next run.
- Keep the WebUI open to start the next run.

### Notifications and the end of the queue

In the classic UI these are buttons in the Queue section. In the new UI they are under **Settings** (the gear).

- **Notifications** sends a message (ntfy, Discord or a webhook) when a run finishes, fails or is stopped, when a vast.ai run needs you, when an automatic LoRA test ends, or when the queue is empty. Job names, steps, instance numbers and the result of such a test leave this PC, and nothing is sent until you add a channel. The channel URLs are secrets kept in `.rulz_settings.json`.
- **Send pictures** (per channel, off) adds a small copy of one picture to the finished, failed and stopped messages: the best probe render, else the newest sample. The picture leaves this PC: anyone who knows a public ntfy topic can see it, ntfy.sh keeps it for a few hours and Discord keeps it. If the picture cannot be sent, the text still arrives.
- **Link to the run** (per channel, off) adds a link that opens the run's **Pictures** page over Tailscale. Start the WebUI with `--tailscale`; without it there is no link. The address holds the names of this PC and of your tailnet.
- **When the queue is empty** can sleep, hibernate or shut down the PC, or run a command. It happens once, after a 60 s countdown you can cancel. It does not happen while anything still runs. A download from vast.ai is waited for: a new countdown starts when it has finished.
- **Keep this PC awake while it works** (Windows only, on by default; **Settings** > **This PC**) stops the PC going to sleep by itself during a training run, a queue that is not paused (this PC's or the Fleet's), a LoRA test, vast.ai runs, sends and downloads, and while **Render on this PC** is switched on for an instance, also between its rounds. The screen can still turn off. A training run that is already going keeps the PC awake until it ends, even if you switch this off.
- **Test the LoRAs when a run ends** (off by default; **Settings** > **This PC**) tests the best, final and newest saves of each finished run before the next queued run starts, and sends you the winner. See [Test LoRAs](topic:test-loras).
- **Warn when a GPU is already in use** (on by default, from 2.5 GB; **Settings** > **This PC**) warns when other programs, such as ComfyUI or a game, already hold that much memory of a GPU the run uses. You see it in the summary before you start, and in the start message and `train.log`, also for queued runs. The run still starts. 0 turns it off. A send to vast.ai never shows it. The GPUs the app is using itself are left out, also for half a minute after that work ends, so a queued run that starts right after another is not checked on the same GPU. The program is not named.

## 4. Find the LoRA

LoRAs are written to:

- `output/<job>/<job>_<step>.safetensors` (one per checkpoint)
- `output/<job>/<job>.safetensors` (the final one)

They are saved in bf16 by default. `<job>` is the [Job name](setting:job_name).
