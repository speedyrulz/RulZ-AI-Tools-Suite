# RulZ Model Quantization Optimizer

Finds, layer by layer, which parts of a ComfyUI image or video model can go to **nvfp4** (smallest, and fastest on RTX
50 cards) or **w6a8** (between nvfp4 and int8 in size) and which should stay at **int8** or bf16. It then builds one
mixed `.safetensors` file that ComfyUI's own loader opens, and checks it against the original on your own workflow (SSIM
and LPIPS).

The app starts these jobs on this PC or on a rented vast.ai GPU and follows each one live. It also has the pages to
write a job, choose the mix from a measurement and compare the result with the original.

## Recent versions

- **0.8.1**: Labels are in normal letters instead of capitals.
- **0.8.0**: A job can run on a vast.ai instance you already rent: choose **My vast.ai instance** under **Where** in New
  job. The instance is never stopped or destroyed, so it keeps costing money until you stop it on vast.ai. The job works
  in a folder of its own there, which is deleted once all results are on your PC.

  The spend and time limits end the job, not the instance. It needs an RTX 50 card or an RTX PRO 6000 and at least 60 GB
  of free disk space.
  - The job page lists the steps, with progress of uploads and copies, and the time and cost against your limits.
  - New job warns when large files must be uploaded first, and the estimates follow a measured run.
  - Runs on vast.ai also connect when the engine is started from a Git Bash window.
- **0.7.4**: In a narrow window the **Destroy** button on the vast.ai page stays in sight at the right edge of the table, so
  you no longer have to scroll sideways for it. Measuring and building are unchanged.

<details>
<summary>Versions 0.2.0 to 0.7.3</summary>

- **0.7.3**: Fixes from an audit of the screens. The Jobs and vast.ai pages keep your keyboard place while they refresh,
  and a dialog keeps Tab inside and gives the focus back. The bars of a calibration and a block test no longer look
  finished while the last run is still going.

  Verify and Mix summary values are no longer cut off. Status words are easier to read in the light theme. A job without
  a name takes you to the name field, and a job whose end was not seen says what to do. Measuring and building are
  unchanged.
- **0.7.2**: Spaces or quotes picked up when copying a file address no longer make a job fail with "no such file in the
  repo". They are dropped when you paste and when a job runs, so jobs saved with them work as they are.
- **0.7.1**: Opening the app after an update no longer reconnects to the old version that is still running in the
  background, which made **New job** say "not found". The old one quits and the new one starts; running jobs carry on. A
  window that was open during the update shows **Restart now**.
- **0.7.0**: **New job** is now a step-by-step guide, and the separate **Job builder** page is gone.
  - Choose what you want to do; the guide asks for the model, the workflow, the test scenes and where to run, and shows
    what is still missing. **Quick**, **Standard** and **Thorough** set how long it tests. Graphics cards are listed by name.
  - The job file is saved for you. Jobs you already have open in the same guide, with every setting kept. Examples open as
    a copy, and a backup is made before a file is replaced.
  - A finished block test offers **Remove blocks** with the numbers filled in, and that offers **Fit a LoRA**.
  - A vast.ai machine is never rented without asking, also from a typed command or **Run again**.
- **0.6.0**: **w6a8**, a third format next to int8 and nvfp4. It stores 6-bit weights: about 20% smaller than int8 and close
  to it in quality, but a little slower. The optimizer measures it per layer and mixes all three by itself. New jobs in
  the **Job builder** measure it; untick it there to leave it out. Jobs and reports you already have work as before. In a
  test with FLUX.2 klein 4B the mixes with w6a8 stayed closer to the original at the same size (see [w6a8](#w6a8)).
- **0.5.1**: Fixes from an audit.
  - vast.ai: a job that builds your own recipe gets that recipe on the rented machine. **End at once** also finds a machine
    with a label of your own, goes on looking after a restart of the app, and leaves a new run's machine alone. One slow
    answer from a new machine no longer ends the run, and errors say why.
  - The original model is never overwritten by a result with the same name and folder.
  - A mistake in a job or recipe is reported before the measuring starts. Folder names with any letters work.
- **0.5.0**: Removing blocks. Many models are a stack of similar blocks, and some still work with fewer of them, which
  makes the file smaller and every step faster. **New job** has three new choices: **Block test** finds the blocks a
  model can best do without, **Remove blocks** writes the smaller file, and **Fit a LoRA** adapts a LoRA to it.

  With MiniMax H3, 8 of the 50 blocks could go without a visible loss in the test clips: 17.87 GB instead of 20.97 GB
  and 1.19 times the speed per step (see [Removing blocks](#removing-blocks)). In a comparison of several models each
  model can now use its own LoRA. The LPIPS score works again with torch 2.16, where it was missing from **Verify** and
  from comparisons.
- **0.4.8**: Measuring the layers with nvfp4 takes less time, most of all for models with large layers and jobs with many
  prompts. A layer's weights now go to the graphics card and are unpacked once, not again for every model call. On an
  RTX 5060 Ti three very large layers with 64 calls take 0.10 instead of 0.59 seconds, and 1.5 to 0.3 seconds the way
  cards without nvfp4 support measure. With small layers the gain is small. The scores are exactly the same.
- **0.4.7**: Speed fixes from an audit. The Jobs page no longer reads the log of every finished job again every 1.5
  seconds: with 200 finished jobs one refresh takes 6 ms instead of 337 ms (measured on a Linux server's processor).

  The all-int8 reference and further builds of one job copy the layers that were just made instead of computing them
  again, and int8 needs about a quarter less processor time; the files are the same byte for byte. A second build of the
  same model does not read the whole file again for its checksum (on the command line: `mqo build --sha-cache FILE`). A
  Civitai model that is already there is read in full only once for its check.
- **0.4.6**: Fixes from an audit of the screens. **Mix** and **Verify** say "Opened" only when the file could really be
  opened, and the line goes away when you open something else. Buttons and fields show clearly when they have the
  keyboard, and the chosen mode is easier to read. (0.4.5 was not released.)
- **0.4.4**: Fixes from an audit of RulZ Model Merger, which uses the same engine. A rented machine that dies during the
  job is given up and destroyed (within minutes when vast.ai says it stopped, after about 30 minutes when it only does
  not answer), not at the time or spend cap.

  A model file that is damaged or whose download stopped early is refused at once, with a message that names it. When a
  machine from an unclear rental request could not be destroyed, the message says so and no longer calls it destroyed.
- **0.4.3**: Fixes from an audit. A run loads exactly the file you chose when another one in ComfyUI's folders has the
  same name. The negative prompt is kept when ControlNet, inpaint or image-to-video nodes sit in between, and Flux, SD3
  and HiDream text nodes work.

  A slow upload or download on a rented machine is limited by the time and spend caps, not by a fixed hour. Layers that
  give NaN or infinite values stay at bf16 and are named in the notes, so the finished report can still be opened.
- **0.4.2**: Safer vast.ai runs. The backup that destroys a rented machine when the run is closed or crashes now also
  survives the program that started it on Windows, opens no window, and is started again when it ends. A second stop no
  longer interrupts the destroy, a stop in the moment of renting looks for the machine for about a minute, and the
  watchdog on the machine keeps trying until it is gone.
- **0.4.1**: Mixes and all-nvfp4 builds of SDXL models now load in ComfyUI. ComfyUI recognises a model by the width of a
  few layers, and nvfp4 stores that width halved, so it answered "Could not detect model type". Those layers now stay at
  int8 or bf16 (two kinds in SD and SDXL models, one in CogVideoX).

  An older `report.json` still works: open it on **Mix** and save the recipe again, then build again. An old recipe that
  puts such a layer in nvfp4 is refused with a message that names it.
- **0.4.0**: Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the app then opens no window by itself. Started the usual way, nothing changes.
- **0.3.0** (launcher 1.47.0): **Job builder**, **Mix** and **Verify** pages, the tools of the old dashboard in the
  app. Jobs and recipes are saved where you choose, a saved job can be run at once, and a job's results open on Mix
  and Verify with one click.

- **0.2.0**: first release in the suite (launcher 1.46.0), in the **Models** category, installed from source. The app:
  New job, Jobs, vast.ai and Settings pages, in the RulZ look with dark and light themes.

</details>

## Install and start

1. Have ComfyUI installed on Windows with its own `venv` (the app looks in `C:\ai\ComfyUI` first; **Settings** can
   point it at another Python). The app installs nothing into it.
2. In the launcher, open **RulZ Model Quantization Optimizer** and press **Install**, then **Launch**. The app opens in
   its own window.

The app keeps running in the background while a job runs. **Quit** (the power button at the bottom left) stops it;
running jobs carry on and show again when you open the app. With nothing running, it quits by itself after 30 minutes.
After an update, open the app again or press **Restart now** in its window to get the new version.

## Keys

vast.ai jobs need the vast.ai API key; gated Hugging Face models need a Hugging Face token, and most Civitai
downloads a Civitai token. Save them once in the launcher's **Settings > Keys** and the app uses them. A `.env` file in
the app's install folder (`VAST_API_KEY`, `HF_TOKEN`, `CIVITAI_TOKEN`) or environment variables win over the
launcher's keys; `HF_TOKEN=` with nothing after it keeps the launcher's token out of this app. The **Settings** page
shows where each key comes from, never its value.

The launcher's Hugging Face and Civitai tokens are used on your PC only. A vast.ai run copies tokens to the rented
machine only when they are in `.env` or the environment (and the job does not set `vast.send_tokens` to `false`), so
for a gated model on vast.ai put `HF_TOKEN` in `.env`, ideally a token limited to what the job needs. The check before
renting says so when a model needs a token the rental would not get.

## Pages

- **New job**: a guide that builds the job step by step.
  1. **Goal**: make a model smaller, find removable blocks, remove blocks, fit a LoRA, build or verify a mix, or open an
     existing job. Shorter goals have fewer steps.
  2. **Model**: a file on this PC, or a pasted Hugging Face or Civitai address.
  3. **Workflow**: a ComfyUI workflow saved with **Workflow > Export (API)**. The app reads which model loader, text
     encoder, VAE and LoRA files it uses, and asks only for what it cannot find.
  4. **Test scenes**: the prompts, and **Quick**, **Standard** or **Thorough**.
  5. **Where**: a graphics card of this PC, a rented vast.ai GPU, or **My vast.ai instance**, one you already rent; for
     both of the last with your limits for money and hours.
  6. **Review**: a summary. **Check the plan** shows what would happen (for vast.ai the offer and the estimated cost,
     without renting); **Start** runs it.

  Every other setting is under **Advanced** in its step, and so is any other `mqo` command (in the first step). Changes
  you did not save are offered again the next time. Removing blocks is explained under [Removing blocks](#removing-blocks).
- **Mix**: open a measurement's `report.json` (**Open report.json**, or **Choose the mix** on the job). Choose the mix
  by an error budget or a target size; the summary shows the size, the speed and the expected change in the output.
  **Layers** lists every layer, where you can pin one to a format. **Save recipe.json** saves the mix (next to the
  report unless you choose another place); a job with that recipe builds and verifies it.
- **Verify**: open a `verify.json` (**Open verify.json**, or **Compare images** on the job). The app finds its images
  from it. It shows the scores of the mix, the all-int8 version and the original with other seeds, and a swipe to
  compare each image with the original.
- **Jobs**: every job with its state and step, progress, time, and for vast.ai the GPU, instance and cost so far; the
  live log; the result files in the run folder. Local jobs that use the graphics card wait in a queue, one at a time.
- **vast.ai**: every instance on your account, the balance and what you spend now, with the job each instance belongs
  to. **Destroy** removes an instance that was left behind.
- **Settings**: the Python that runs the jobs, how many local GPU jobs may run at once, and the key status.

## w6a8

Use it when a mix has to be smaller than int8 and nvfp4 changes the picture too much. It runs on RTX 20 cards and newer.
Measured with FLUX.2 klein 4B (1024x1024, 4 steps, RTX PRO 6000, 12 images each); SSIM is the similarity to the
original's images (1.0 = the same picture):

| Model | File | Time per step | SSIM |
| --- | --- | --- | --- |
| Original | 7.75 GB | 110 ms | |
| All int8 | 4.07 GB | 83 ms | 0.960 |
| All w6a8 | 3.27 GB | 90 ms | 0.934 |
| Mix without w6a8 | 3.26 GB | 76 ms | 0.856 |
| Mix with w6a8 | 3.26 GB | 89 ms | 0.925 |
| Mix without w6a8 | 2.83 GB | 73 ms | 0.809 |
| Mix with w6a8 | 2.85 GB | 79 ms | 0.848 |

- These mixes were made with **Speed priority** at 0% on the **Mix** page. At its default of 25% the optimizer prefers the
  faster nvfp4: the 3.27 GB mix with w6a8 then takes 77 ms per step and scores 0.864. Choose 0% when quality matters
  more than speed.
- This is one model on one card. Other models and cards give other numbers.
- With three formats the model-output test takes about 50% longer than with two.

## Removing blocks

This makes a model smaller and faster without training, at the cost of some quality. How many blocks a model can spare
differs per model, so test first. Everything is on the **New job** page:

1. **Find removable blocks** (the block test): runs your workflow and skips one block at a time, then the least
   important ones together. The result lists the blocks from least to most important, with the change and the speed for
   growing sets. It always uses this PC's graphics card, and it changes no model file. When it is finished, the job has a
   **Remove blocks** button that opens step 2 with the measured sets to choose from. For MiniMax H3 there is an example job.
2. **Remove blocks**: choose the model, the block numbers (such as `6-11,13,15`) and the name of the new file. The original
   is only read, and an existing file is never replaced. ComfyUI's own loader opens the new file.
3. **Fit a LoRA**: a LoRA made for the full model does not fit the smaller one. This writes a copy that does. Do it for
   every LoRA you use with the smaller file: ComfyUI also accepts one that was not fitted, but applies it to the wrong
   blocks.
4. Render a few of your own scenes with the new file before you rely on it.

Measured with the int8 MiniMax H3 reference-to-video model (832x480, 124 frames, RTX PRO 6000) on four scenes: 20 steps
with one seed each, and 4 steps with the turbo LoRA and three seeds each (one for 16 blocks). Judged from stills, a speech
recogniser, and measured motion and sound level:

| Removed blocks | File | Speed per step | 20 steps | 4 steps, turbo |
| --- | --- | --- | --- | --- |
| none | 20.97 GB | 1.00x | | |
| 8: `6,8-11,13,15,16` | 17.87 GB | 1.19x | No loss seen | No loss seen in the picture; a quieter background in one scene |
| 10: `6-11,13,15,16,23` | 17.10 GB | 1.25x | No loss seen | Less camera movement, more smearing in busy scenes |
| 12: `4,6-11,13,15,16,23,24` | 16.32 GB | 1.31x | The action scene followed the prompt less well | As with 10 |
| 16: `4,6-11,13,15,16,18,20-24` | 14.77 GB | 1.47x | Prompt not followed in the action scene | Noisy textures and body errors |

- For MiniMax H3, remove 10 blocks when you render with 20 steps, and 8 with the turbo LoRA. A finetune may need other
  blocks: test it first.
- The same seed gives another take than the full model does, as a different seed would.
- The VRAM that ComfyUI shows may not drop, because it fills the card with as much of the model as fits. On a card that
  cannot hold the whole model, less has to be fetched from RAM.
- Some models are refused, because ComfyUI expects a fixed number of blocks (Stable Diffusion 3, HiDream, OmniGen2,
  Mochi and others) or uses the block numbers for something else (Chroma, Wan VACE and others).

## Stopping a job

- **Stop** works like Ctrl+C. A vast.ai run destroys its instance first, so it costs nothing more.
- A job on **your own instance** is ended there by both buttons, and the instance keeps running. After a stopped or failed
  job its folder stays in `/root/mqo-own` on the instance until you delete it.
- **End at once** is for a job that does not stop. For a vast.ai run the app then looks for the job's instance on your
  account for about 3 minutes and destroys it. If you quit during that time, the search goes on at the next start. Check
  the **vast.ai** page afterwards.
- Starting a vast.ai run, or running one again, asks first and shows the job's spend and time limits. The same job
  cannot run twice at once.

## Safety

The app is reachable only from this PC, and only from your own Windows account: its page gets its key from the address
the launcher opens. Its job list, logs and settings are kept in `%LOCALAPPDATA%\RulZ Model Quantization Optimizer`.
A large model needs a lot of RAM while it is measured; the engine stops a job before Windows runs out of memory.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Model-Quantization-Optimizer/README.md#readme)
