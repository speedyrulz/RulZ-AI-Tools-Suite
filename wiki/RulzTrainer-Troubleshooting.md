# Troubleshooting

## Out of GPU memory

Use a smaller (int8 or nvfp4) model, a lower resolution, or block swap.

<details><summary>What to try, in order</summary>

1. Use `int8_convrot` (or `nvfp4` on RTX 50-series) for the diffusion model.
2. Keep gradient checkpointing on and batch size 1.
3. Lower the training resolution.
4. Set **Block swap** to stream part of the model from system RAM.
5. On two GPUs use model split.

The trainer already retries a step that runs out of memory with fewer blocks kept uncheckpointed. It gives back what the
failed try held first, and the step's pictures count once in the loss and region watch. A race with one configuration
per GPU trains the same pictures again too, instead of going on with the next ones. See
[Models and memory](RulzTrainer-Models-and-memory).

Since 3.9.0 a run that still ends because memory ran out is started again by the WebUI (*Out-of-memory retries*,
default 3): from its newest training state on the same settings, then one step lighter if it runs out again at about
the same point.

- Each try is written at the top of the new `train.log`, and the failed try's logs are kept as `train_oom1.log` and
  `console_oom1.log`.
- When locking system RAM failed (`CUDA error: out of memory`) and activation offloading is on, the lighter step turns
  that off first, since more block swap would lock more RAM.
- When it gives up, the end of `train.log` says why and what to change.
- It does not retry a run you killed or stopped, a race or full fine-tune past its first steps (they keep no training
  state), or system memory more than once (more block swap would take more RAM).

</details>

## Training is suddenly several times slower (Windows, NVIDIA)

The NVIDIA driver is probably spilling into system RAM. Set *CUDA - Sysmem Fallback Policy* to **Prefer No Sysmem Fallback** in the NVIDIA Control Panel's Global Settings.

Since 4.46.0 the training log and the Monitor warn when steps get 1.6x, and again 3x, slower than at their fastest, so this shows up without watching the step times yourself.

<details><summary>Why it happens, and the setting to change</summary>

The NVIDIA driver can let a run that no longer fits the card spill into system RAM instead of failing (Task Manager
shows it as *Shared GPU memory* in use). Nothing crashes; each step just takes several times as long.

It often starts after a driver or Windows update, which turn the setting back on.

Open the NVIDIA Control Panel, *Manage 3D settings*, **Global Settings**, set *CUDA - Sysmem Fallback Policy* to
**Prefer No Sysmem Fallback**, press Apply and restart the WebUI.

- Use Global Settings, not Program Settings: the `python.exe` inside `venv` only starts another Python, so a setting
  on it never reaches the training.
- With the fallback off, a run too large for the card stops with an out-of-memory error instead; see the section
  above.

(From Fizgig's release notes of 11 November 2026; not measured with RulZ AI Trainer.)

</details>

## SDXL trains slowly and the GPU load is low

SDXL's many small GPU calls wait on the CPU. Training in bf16, compiling the model and using one GPU help.

<details><summary>What helps, with measured step times</summary>

SDXL is a small model: at 512 to 1024 px each step is thousands of small GPU calls, and on many PCs (Windows in
particular) the CPU takes longer to start each call than the GPU takes to run it. Task Manager then shows a low GPU
load. What helps, measured on an RTX 5060 Ti at 512 px (since 3.31.0):

- `transformer_quant: none` (bf16, about 5 GB). int8 and int8_convrot run extra calls per layer: 2.4 s per step
  against 1.44 s in bf16.
- `compile_model: auto` or `true`: 1.44 s to 0.83 s per step. The first steps are slow while it compiles.
- `gradient_checkpointing: false` when the card has room (about 7 GB at 512 px): 0.83 s to 0.48 s.
- One GPU. Data parallel feeds both GPUs from one process, so a CPU-bound SDXL run gets slower with two.

</details>

## A run stopped with an error

The run saved its LoRA and a training state first; the log says which folder to resume from.

<details><summary>How to resume, and what is saved</summary>

The run saves its LoRA and a training state from its last finished step first, and the log names the folder to resume
from: put it in *Resume from training state folder*.

- Since 3.35.0 Start refuses a folder that is not a complete state, and names the newest state when you picked the job
  folder that holds them.
- A race saves the configurations that were training, without a state, so it cannot be resumed.
- A hard kill or a power cut skips this save, so resume from the last regular state.
- Since 4.1.0 an error in the middle of an optimizer step saves the LoRA but no training state (resume from the last
  regular one), and resuming in the same job folder keeps the earlier `train.log` and `console.log` as
  `train_segment<N>.log` and `console_segment<N>.log`.

A failed sample, probe or self-training round does not stop the run: the log shows why, and training goes on without it.

- **Samples:** when one sample prompt fails, only its picture is missing. The other pictures of the round are saved and
  scored as usual, and the log names the prompt that failed.
- **Out of GPU memory in a sample:** the pictures of that size and larger are left out of that round, smaller ones still
  render. The next round tries all of them again. To make them fit, lower the sample size or *Frames per sample*.
- **Probes** still count as a whole: a likeness score compares a fixed set of pictures, so a set with a gap is not used.

</details>

## "terminate called without an active exception" after a finished run (4.129.1)

Nothing was lost. The line comes after "Done. Final LoRA", once the LoRA is saved and the run is marked finished, and the
Monitor and the queue count the run as finished. Fixed in 4.129.1.

<details><summary>What caused it</summary>

Before 4.129.1 a run that kept its weight average in system memory (*Weight average in system memory* on, or on auto
with block swap) could end this way, with exit code -6 (134 in a shell).

- The average's background thread still held its last update, the average's own copies among it, and freed it while
  Python was shutting down; Python then ended the thread in the middle of that, and the C++ runtime stopped the
  process.
- It was seen on one rented RTX 5090 machine only, with block swap on, in 4.128.0 to 4.129.0; why it needed those is
  not known.
- Since 4.129.1 the thread lets go of each update as soon as it is done, and the run ends the thread before the
  process exits: on that machine 5 of 6 runs aborted before the fix and none of 3 after.
- Only tools that read the exit code noticed: the benchmark script counted such runs as failed.

</details>

## "Step left out: its gradients are not finite"

That step held broken numbers, so it was skipped and the LoRA is unchanged. An odd one is harmless.

- The line names the pictures the step trained on (up to four). The same picture in every such line is the likely
  cause: turn on **Force re-cache** once, and take the picture out if that does not help.
- 25 in a row stop the run, because it is diverging: try a lower learning rate or another quantized backward.
- An undecided race goes on, because its probes drop that configuration; a race's winner training on alone stops like
  any run.
- The identity loss line of the loss chart has no point for that step.

## A model download stopped partway

Start the run again: the download picks up where it stopped.

- Since 2.44.1 a model folder counts as downloaded only when every file its index lists is there.
- Before, a download that stopped after its first files could be loaded with parts missing and fail with missing
  weights.
- An InsightFace pack that stopped unpacking is unpacked again the same way.

## Hugging Face refused the saved login

Hugging Face refuses an expired or revoked login, even for a public model. RulZ AI Trainer then downloads the model
without it and says so once in the log. A gated or private repo needs a login that works, so the run stops there: log in
again with `hf auth login`, or put a new token into the `HF_TOKEN` environment variable if yours comes from there. To
forget an old login, run `hf auth logout`.

## The Monitor says "No face scores in this run" (4.123.1)

The face model could not be loaded, so the run trains without likeness scores: no likeness chart, no best checkpoint by
likeness and no early stop on it. The notice gives the reason; click it to read all of it. Before 4.123.1 only the log
said so.

- **The download failed**: stop the run and start it again; it tries the download again at the start. The Trainer already
  tried up to four times, switching between Python's own downloader and `curl` where the machine has it. If it keeps
  failing on a rented machine, that machine probably has trouble reaching GitHub: use another one.
- **No face was found in the reference pictures**: pick other ones, with a clear face looking at the camera.
- A similar notice about body scores means the same for the body references.

If body references are set and work, the body scores still count.

## The run refuses a setting at start

Since 2.44.1 the trainer checks these before it loads the model, and the message names the setting:

- the learning-rate scheduler, timestep sampling and loss weighting must be ones it knows
- batch size and gradient accumulation must be 1 or more
- caption dropout must be between 0 and 1.

Fix it in the config file, or pick it again on the Train tab.

## "face_refs is set, but face scoring cannot load" (4.72.1)

The face libraries (insightface and onnxruntime-gpu) do not load, and a run with face references that scores its
pictures (samples, probes, the identity loss, self-training and the like) refuses to start rather than train without
face scores.

The usual cause is two builds of onnxruntime in the Trainer's Python: insightface 1.0 and later install the CPU build
`onnxruntime` beside `onnxruntime-gpu`, and the two overwrite each other's files.

The message says so when both are installed. The same mix can also leave face scoring working on the CPU only.

Run the installer again: update the Trainer in the launcher (or run `install.bat`), run `install.sh` on Linux, or on a
vast.ai instance run `bash install.sh system` in `/workspace/RulzTrainer` with `/venv/main` active.

Since 4.72.1 the installers keep the GPU build alone.

- To do only that step, run `python scripts/fix_onnxruntime.py` in the Trainer's folder with the Trainer's Python (add
  `--uv uv` where uv is installed).
- It first checks that the GPU build can be downloaded and changes nothing when it cannot.
- To train without face scores instead, clear the face references (`face_refs`).

## Samples look like noise or ignore the prompt

Usually an old text cache or the wrong sampler settings for a turbo LoRA.

<details><summary>Causes and fixes</summary>

- A MOSS-Image run from before v1.2.0 may have read prompts with the wrong tokenizer. Update, and the affected text caches
  are re-encoded automatically.
- With a turbo LoRA the sampler must use its own settings (4 to 12 steps, guidance 1; MOSS-Image in a new setup: 8
  steps, guidance 2); a plain model needs its full steps and guidance. The log warns when the two are mismatched.
- Previews on another model, or MOSS-Image without its turbo LoRA after training Krea 2 first: before 2.27.0 the
  hidden "Preview with Krea 2 Turbo" sampling model stayed set after a model switch. Update; Start now names any other
  model's file still set (clear it, or set it to auto). A turbo or sampling LoRA that fits none of the model's layers
  now stops the run with an error.
- Check that the sample VAE matches the model (MOSS-Image uses the Flux2 "small" VAE).
- With ai-toolkit's Automagic 4 the learning rate climbs 1.6% a step on a noisy loss (doubling every 44 to 100 steps)
  and the LoRA turns to noise after a few hundred steps (ai-toolkit issues #1084 and #1091).

  ostris has since taken Automagic 4 out of ai-toolkit's UI, and RulZ AI Trainer removed its own `automagic4` in
  4.159.0: a config naming it loads as `automagic5`, ai-toolkit's newer Automagic 5 (experimental, not yet run on a
  real model here).
- Look at the Monitor's **Gradient norm** chart (since 2.26.0). A norm that climbs steadily, sits above the dashed clip
  line on most steps, or shows "not finite" means the learning rate is too high for this run; lower it or keep
  **Max grad norm** on.

</details>

## "No face" in the probes or the dataset scan

The detector can miss a face that fills the whole frame; the trainer retries it on a larger canvas. If the face is
turned away or cropped, add front-facing references. A body score needs shoulders and hips in the frame.

## SAM 3 does not load

`facebook/sam3` is gated on Hugging Face. Accept its license on the model page and log in with `hf auth login` (or put
`HF_TOKEN` in the environment). Without it body proportions use MediaPipe alone. The default `appearance` body score does
not use SAM 3.

## Crash in the body scan on some images

MediaPipe 1.0.0 and 1.0.1 abort the whole program when reading a person mask of some image widths. RulZ AI Trainer works
around it on those versions; upgrading MediaPipe to 1.1 or newer removes the need.

## A run looks stuck before its first step

Loading the model and preparing the pictures can take minutes. The run strip shows what it is doing.

<details><summary>How to tell working from hung</summary>

Loading a model, caching latents and scoring the face references can take minutes with the step still at 0.

**The run strip's second line** (3.16.0) says:

- how long the stage has run, and how far it is when the stage reports it
- the trainer's CPU use (since 3.19.1 in cores against the CPUs the machine allows, "1.3 of 11.5 cores")
- how long since its status or log last changed, and the newest log line

**It is working** when a stage is counting, the CPU use is above zero, or the Monitor (every view) shows a GPU load. A
model download logs its progress too (since 3.19.1, a line per 2% or every 15 seconds).

**It is likely hung** when the line turns amber (no status update and no log line for 10 minutes) and the CPU and GPU sit
near 0%. Look at the end of the log (*Log & files*), then *Kill* it and start again.

</details>

## Uploading many photos fails

Before 3.16.0 the Dataset tab sent every file picked in one request, so a connection that dropped anywhere in a large
batch (common on a phone) lost all of it, and the WebUI's log showed nothing because the request never arrived.

Update to 3.16.0 or later: files go one at a time in 8 MB pieces and a dropped piece is sent again.

If the box still ends with *not sent: the connection to the machine was lost*, drop those files again; the ones that
arrived stay.

## The WebUI cannot find my files on a remote machine

Native Browse dialogs only work on the machine whose screen you are looking at.

From another device (Tailscale, a vast.ai instance, a machine with no display) *Browse* opens a browser of the
server's own files inside the page instead; you can also type the server's path, or upload on the Dataset tab.

## My LoRA does nothing in ComfyUI

FIBO 2.0 LoRAs need diffusers, PAN 2 needs a ComfyUI build that knows it, and some older Krea 2 or Qwen-Image 2.1 files need a different strength.

<details><summary>By model</summary>

- **FIBO 2.0**: RulZ AI Trainer's FIBO LoRAs are in the diffusers layout, which ComfyUI's loader does not map; use them
  in diffusers. See [ComfyUI](RulzTrainer-ComfyUI).
- **PAN 2**: stock ComfyUI does not know the model; use a build with PAN 2 support.
- **Krea 2 or Qwen-Image 2.1 from before 3.18.0**, with an alpha other than its rank: ComfyUI applies the file at
  rank / alpha times the trained strength; set the LoRA strength to alpha / rank.
- **MiniMax-H3-Image looks weaker than in the samples**: ComfyUI's dynamic VRAM loading applies the LoRA about 15%
  weaker (Fizgig's report); start ComfyUI with `--disable-dynamic-vram`.
- **LoRA Isolation**: prompt with the joined trigger word (`gweltman`, not `gwelt, a man`).

</details>

## A resume is refused (4.21.0)

A training state that was trained as a different model family, network type, rank, LoKr factor, OFT block size, DoRA
setting or target groups is refused, and so is a downloaded state with no saved settings.

- A different model file or quantization only warns.
- Pick the state of the same setup, or switch on **Resume even when the model, rank or targets differ** on the Train
  tab, which turns the refusals into warnings.
- Wan 2.2 A14B is the exception: a state whose experts were trained on other base weights or another expert switch
  stays refused even with the switch on, because it would train a mix of two runs.
- A state made on this PC that PyTorch's safe loader refuses loads only with the environment variable
  `RULZ_ALLOW_UNSAFE_STATE=1`; set it only for a state you trust.

See [Cloud and remote](RulzTrainer-Cloud-and-remote#resume-points-off-the-instance-4210).

## A vast.ai send, download or Render on this PC does not go through

Read the message first: a refused send now says why (4.25.1). Since 4.140.0 a job name that is taken is no reason any
more: the send takes the next free name (`my_lora_001`, ...) and says so on its card.

<details><summary>What the messages mean</summary>

- **A download list is refused.** File names an instance sends must be plain Windows file names (no `:`, no device
  names such as `CON` or `NUL`, no trailing dot or space); a list that breaks the rule is refused before anything is
  written, and a destroy after the send then stops the instance instead (4.15.1).
- **A rent needs settling.** A rent whose answer was lost is never sent again: your account is searched for it, and no
  other rent is possible until that is settled.
- **Nothing moves on the Fleet.** The queue, the downloads and the watches work only while the WebUI on your computer
  runs, or `python scripts/vast/rulz_fleet.py daemon`.
- **Render on this PC says Not ready.** The message says why. Most often the two installs differ (the instance and
  your computer must run the same RulZ AI Trainer version), or a model file the run needs is missing on this PC or has
  a different size. The instance renders those rounds itself meanwhile.
- **Destroy after the run turned into a stop.** It only destroys an instance this app rented, and only when every
  run ended well and every file but the resume states is downloaded; otherwise it stops the instance and says why.

See [Cloud and remote](RulzTrainer-Cloud-and-remote).

</details>

## The WebUI on a vast.ai instance does not load, or takes long (4.69.2)

Most of a slow start is the host downloading the image, before anything of RulZ AI Trainer runs. A page that stays on the portal's loading screen after a restart was a bug, fixed in 4.69.2.

<details><summary>What to check, by symptom</summary>

- **vast.ai shows the instance as loading for many minutes.** The host is downloading the image (12 GB). A host that
  already has it starts in about a minute; which hosts have it changes, because the image is rebuilt from time to
  time. Hosts with a fast download (the search's *inet down*) are quicker, and a host you rented before may still
  have the image.
- **The instance runs, but the RulzTrainer link shows the portal's loading page.** The install is still going, or it
  failed. Open the Instance Portal's log viewer (or `/var/log/portal/provisioning.log`): it shows each step and, since
  4.69.2, how long the code and the requirements took.

  The image runs a failed install again (three tries, then once on every restart of the instance).
- **It loaded before, and after an update or a restart of the WebUI it does not.** Before 4.69.2 a WebUI restarted
  while a browser tab was connected could come back on port 17871 instead of 17870, where the portal never looks.
  `supervisorctl restart rulztrainer` on the instance (Jupyter's terminal, or ssh) a minute later brings it back; an
  instance on 4.69.2 or later keeps its port. `/var/log/portal/rulztrainer.log` shows the port it listens on, or
  why it did not start.
- **The WebUI that loads is a very old version.** A template made before the app moved into the RulZ AI Tools Suite
  points at the old repository, which no longer gets updates. Create the template again with
  `bash scripts/vast/create_template.sh` and rent from the new one.
- **The portal's tunnel link does not open.** The Cloudflare tunnel links can take a while to work or fail; the
  instance's direct link (its IP address and the port mapped to 7870) does not depend on them.

See [Cloud and remote](RulzTrainer-Cloud-and-remote#vastai).

</details>

## Still stuck

Open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with the contents of `output/<job>/train.log`.
