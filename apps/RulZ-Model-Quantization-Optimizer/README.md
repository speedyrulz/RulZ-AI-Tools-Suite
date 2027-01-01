# RulZ Model Quantization Optimizer

Finds, layer by layer, which Linear layers of a ComfyUI diffusion model can go to
**nvfp4** (smallest, fastest on RTX 50-series) or **w6a8** (between the two in size) and which should stay at
**int8 convrot** (near-lossless) or bf16, then builds the mixed `.safetensors` file ComfyUI's stock loader opens. It can also find the
transformer blocks a model can do without and write a smaller, faster copy without them. Part of
[RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite), whose launcher installs it. Guide:
[the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Quantization-Optimizer).

![The Jobs page: a vast.ai run measuring layers, a local run calibrating and a verify waiting in the queue](docs/screenshots/01-jobs.png)

- **App** (`mqo/app/`): a Windows app that writes jobs, starts measurements, verifies and builds, on this PC or on a
  rented vast.ai GPU, follows each one live (step, progress, time, cost and log), and has the dashboard's tools
  to choose the mix and compare the result. See *The app* below.
- **Engine** (`mqo/`, Python, command `mqo`): runs inside a ComfyUI venv, locally (Windows or Linux) or on a
  rented vast.ai GPU. It runs your own ComfyUI workflow to capture real layer inputs, measures each
  layer's error and speed in each format, builds the mix, and checks it with SSIM/LPIPS.
- **Dashboard** (`dashboard/index.html`): load `report.json`, pick the mix by error budget or VRAM target,
  export `recipe.json`, view `verify.json`, and build `job.json` files. The app shows it as its
  **Mix** and **Verify** pages; it also works on its own as a claude.ai artifact.

File formats: [docs/CONTRACTS.md](docs/CONTRACTS.md). Module layout: [docs/LAYOUT.md](docs/LAYOUT.md).

## The app

Double-click **start-windows.bat** (or start it from the RulZ AI Tools Suite launcher). It opens in its own
window; jobs run with the Python of your ComfyUI venv (`C:\ai\ComfyUI\venv`, changeable in **Settings**).
From a terminal: `python -m mqo app`.

- **New job**: a guide that builds the job step by step, checks what is missing and shows the plan before it starts.

<details>
<summary>What the guide asks, and where job files are saved</summary>

- **New job**: a guide that builds the job step by step. Choose the goal (make a model smaller, find removable blocks,
  remove blocks, fit a LoRA, build or verify a mix, or open an existing job), then the model, the ComfyUI workflow, the
  test scenes with **Quick**, **Standard** or **Thorough**, and where it runs (this PC, a rented vast.ai machine, or a
  vast.ai instance you already rent).

  It reads the workflow, says which files it found, and names what is still missing. **Check the plan** shows the plan
  (for vast.ai the offer and the cost estimate, without renting); **Start** runs it. **Advanced** in each step has every
  other setting, and any other `mqo` command.
  - Job files are saved in `job-files` in the app's data folder (another folder can be chosen under **Advanced**). An
    example, or a file a job is using, is saved as a copy. Before a file is replaced, a backup goes to `job-backups`.
    Settings the page does not show are kept.
  - A finished block test offers **Remove blocks**, and that offers **Fit a LoRA**, with the fields filled in.

</details>

- **Mix**: open a run's `report.json` (or **Choose the mix** on its job) and pick the mix by error budget or VRAM
  target, layer by layer in **Layers** if you like; **Save recipe.json** puts it next to the report.
- **Verify**: open a `verify.json` (or **Compare images** on its job); its images are found from it. Scores per model
  and seed, and a swipe to compare the mix with the original.
- **Jobs**: every job with its state, step and progress (calibration runs, measured layers, verify images), time,
  and for vast.ai the GPU, instance and cost so far; the live log; and the result files in its run folder.
  Local jobs that use the GPU wait in a queue, one at a time (**Settings** can allow more); dry runs and vast.ai
  jobs start at once.
- **Stop** stops a job as Ctrl+C would: a vast.ai run destroys its instance before it ends. **End at once** is for a job
  that does not stop; for a vast.ai run the app then looks for the job's instance on your account for about 3 minutes
  and destroys it (the run's own reaper does too, once it has started).

  If you quit during that time, the search goes on at the next start. A job on your own instance is different: both
  buttons end the job there and leave the instance running.
- Starting a vast.ai run, or running one again, asks first and shows its spend and time limits. The same job cannot
  run twice at once.
- **vast.ai**: every instance on your account, the balance and what you are spending now, with the job each
  instance belongs to. **Destroy** removes an instance that was left behind.

Jobs keep running when the window is closed, and show again when you open the app.

<details>
<summary>Closing the window, updates and who can reach the app</summary>

Jobs keep running when the window is closed, and show again when you open the app. The app runs in the background until
you press **Quit** (the power button) or it has been idle for 30 minutes with nothing running. After an update, opening
the app replaces an older version that still runs, and a window that was open offers **Restart now**.

Only this PC can reach it, and only your own Windows account can use it: the page's key is handed over in the address
the app opens, never served. If the page says the token is wrong (the app was restarted), open it again from its
shortcut. Its job list, logs and settings are kept in `%LOCALAPPDATA%\RulZ Model Quantization Optimizer`.

</details>

| New job | Light theme |
| --- | --- |
| ![The New job page: the steps, the goals and the summary of the job](docs/screenshots/02-new-job.png) | ![The Jobs page in the light theme](docs/screenshots/03-jobs-light.png) |

![The Mix page: a report loaded, the size, speed and error of the mix, and the error budget](docs/screenshots/04-mix.png)

## Workflow

1. **Make a calibration workflow.** In ComfyUI, build a normal text-to-image workflow for the
   model (loader, text encoder, sampler, VAE decode, SaveImage) and export it with
   *Save (API format)*. mqo swaps in the job's prompts, seeds and steps.
2. **Write a job.** Use the app's **New job** page (or the *Job builder* tab of the dashboard on its own), or copy the example in
   CONTRACTS.md. The model source can be a local file, `hf:owner/repo/path/file.safetensors`,
   `civitai:<modelVersionId>` or a civitai.com model URL.
3. **Run the measurement** (PowerShell, with the Python of the ComfyUI venv).
   ```powershell
   cd "path\to\RulZ Model Quantization Optimizer"
   C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo run path\to\job.json --dry-run   # plan / vast.ai cost estimate
   C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo run path\to\job.json
   ```
   This writes `runs/<name>/report.json`. Write paths in a job with forward slashes
   (`C:/ai/ComfyUI`). On Linux, run `scripts/run-capped.sh run path/to/job.json` instead (see
   *Memory safety* below).
4. **Choose the mix** on the app's **Mix** page and save it as `recipe.json` (in the dashboard: copy the recipe).
5. **Build and verify.** Add `"recipe": "recipe.json"` to the job and run it again, or:
   ```powershell
   C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo build recipe.json --model <model.safetensors> --out <mixed.safetensors>
   C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo verify job.json --recipe recipe.json
   ```
   Open `verify.json` on the app's **Verify** page (in the dashboard: load it with its PNGs).

## Memory safety

Calibration keeps one copy of the model (and text encoder) in RAM for all its runs, makes every
run really execute the sampler, and frees everything before `measure` and `verify`. These stop a
run that still grows:

- **RAM guard** (Windows and Linux): stops `mqo` with exit code **86** when it uses too much memory or the system runs low.
- **`scripts/run-capped.sh`** (Linux only): the recommended way to run large models there, with a hard limit from the kernel.

<details>
<summary>What each one checks, and the settings</summary>

- **RAM guard** (in `mqo`, local `calibrate`/`measure`/`verify`/`build`/`run`/`depth`, on Windows and
  Linux): checks once before loading and then every 0.25 s, and exits with code **86** and one
  line on stderr when
  - mqo's own memory goes over `local.max_ram_gb`. Default: 70 % of total RAM, or 90 % of the
    cgroup cap when one is what limits the machine (as under `run-capped.sh`). An opened
    (memory-mapped) model file is not counted until it is copied. On Linux this is anonymous +
    shared + swapped memory; on Windows it is the process's private memory in RAM (the "Memory"
    column of Task Manager), without what was moved to the page file;
  - the system's available memory drops under `local.min_free_ram_gb`. Default: 8 GB or 10 % of
    total RAM, whichever is smaller (`0` switches it off). On Windows this is the smaller of the
    free RAM and what is left of the commit limit (RAM + page file), because programs start to
    fail when that runs out;
  - it cannot read the numbers (8 failed polls in a row: it fails closed).

  On Linux, total RAM is the smaller of the machine's and the smallest cgroup `memory.max` of
  mqo's cgroup and its parents.
- **`scripts/run-capped.sh`** (Linux only): the kernel-enforced backstop and the recommended way
  to run large models there. It starts `mqo` in a systemd scope with `MemoryMax` (`MQO_MEM_MAX`,
  default 48G) and no swap, so the kernel kills only that process if it ever leaks. It refuses to
  run if `systemd-run --user` does not work.

</details>

The RAM guard is a Python thread, so a native call that holds the GIL, or a machine that is
already swapping hard, can delay it. Windows has no second net behind it: before a large model,
close other memory-heavy programs, or lower `local.max_ram_gb` in the job.

## Local runs

- `local.cuda_device` picks the card, in torch/ComfyUI numbering. That can differ from the numbers `nvidia-smi` shows.
- Fast nvfp4 needs an RTX 50-series card. On a PC with an RTX 4060 Ti as 0 and an RTX 5060 Ti as 1, use `1`.
- If your ComfyUI server uses the same card, run local jobs when it is idle.
- Large models (20B+) offload to system RAM and are slow.

## vast.ai runs

Set `"target": "vast"`. The keys come from the environment, then a `.env` file in the project root (git-ignored,
see `.env.example`), then the keys saved in RulZ AI Tools Suite's launcher (**Settings > Keys**):

```
VAST_API_KEY=...
HF_TOKEN=...        # for gated/private Hugging Face repos
CIVITAI_TOKEN=...   # most Civitai downloads need it
```

A key set in `.env` wins, even when it is empty: `HF_TOKEN=` keeps the launcher's token out of mqo. A vast.ai run
copies `HF_TOKEN` and `CIVITAI_TOKEN` from the environment or `.env` to the instance, unless the job sets
`vast.send_tokens` to `false`. A token saved only in the launcher is used on this PC but never sent to a rental, like
in the suite's Training Captioner: to send one, put it in `.env`.

The runner rents the cheapest matching offer (default RTX 5090, Blackwell only, under `max_dph`), clones
`speedyrulz/ComfyUI` on it, downloads `hf:`/`civitai:` files directly on the instance, uploads local-only files, runs
the job, downloads the results and the built model to your PC, and **always destroys the instance**: on success, on
error, on Ctrl+C, and when `max_total_usd` or `max_hours` is reached.

Two backups cover the rest: a small hidden program on your PC destroys the instance within seconds when the runner is
closed or crashes (it is started again when it ends itself), and a watchdog on the instance destroys it after
`max_hours` if your PC is off or loses the connection.

Both can fail when vast.ai or the instance does not work, so look at the vast.ai console after a run that ended badly.
Always try `--dry-run` first to see the offer and estimated cost.

<details>
<summary>For a program that starts mqo</summary>

For a program that starts `mqo`: `MQO_SSH_KEY` names the private key file `ssh` and `scp` use (default:
their own choice; on Windows these are Windows' own programs when it has them, also in Git Bash),
`vast.label` in the job sets the instance's exact label, and
`MQO_REAPER_MUST_OUTLIVE=1` refuses a rental when Windows would end the backup on your PC together
with that program.

</details>

## Your own vast.ai instance

To use a machine you already rent, choose **My vast.ai instance** under **Where** in **New job** (in a job file:
`"target": "instance"` and `vast.instance_id`). The list shows your instances; one that this program rented (its label
starts with `mqo-`), that a job here is using, or that is not running cannot be chosen.

- The instance is **never stopped or destroyed**. It keeps costing money after the job until you stop it on vast.ai.
- **Most money for this job** and **Most hours** end the job, not the instance.
- The job works only in its own folder, `/root/mqo-own/<run>`. The folder is deleted once all results are on this PC;
  after a failure it stays, and the log names it.
- **Stop** ends the job on the instance. **End at once**, or a crash, makes the app try to end it and say on the job
  whether that worked. It also ends by itself at its time limit.
- It needs your vast.ai key (to list your instances) and the SSH key the instance accepts.

## Custom node packs on vast.ai

Run `python -m mqo node-packs --comfy-root C:/ai/ComfyUI --workflow workflow.json --check`
to identify the packs used by an API workflow. Add the desired packs to the job as
`"custom_node_packs": [{"name": "PackName", "source": "/absolute/path/PackName"}]`.

<details>
<summary>What is sent, the size limits and local jobs</summary>

Only Git-tracked files, registry `.tracking` files, or a single Python file are sent;
the allowlist excludes caches, outside symlinks and Git metadata, and rejects possible
secrets in credential-named keys and non-placeholder string values, including nested JSON and configuration lines.
Each pack is limited to 400 MiB and all packs to 800 MiB. On the rental,
requirements are installed and the workflow's node types are checked before model downloads.
Vast jobs always load custom nodes, matching the preflight. Local jobs ignore `custom_node_packs` and use `local.load_custom_nodes` instead.

</details>

## Comparing with an all-int8 model

Verify can also build and render a model with every layer in int8, so you see what your mix gains over it.

<details>
<summary>How to switch it on, and what it costs</summary>

`verify.references: ["int8_convrot"]` (the example job has it, the box "Also compare with a model that is all int8"
writes it) makes `mqo verify` and `mqo run` also build a model with every layer in that format
(`<model>_mqo_all_int8_convrot.safetensors` next to the mixed model) and render it with the same seeds.

The Verify tab then compares original, all-int8 and your mix: file size, step time, speed, sampling VRAM, SSIM and LPIPS
against the original, with a Left/Right picker on every sample. Cost: disk about the size of the int8 model, and one
more render set per reference.

Verify also reports `sampling_vram`, the diffusion model own VRAM while sampling (weights plus working memory), because
the whole workflow peak includes the text encoder.

</details>

### Reading SSIM: the different-seed floor

`verify.seed_floor: true` (the box "Also render the original with other seeds", on by default) makes the original model
also render every verify prompt at `seed + 1000` (`verify.floor_seed_offset`), in the same loaded session. That image is
scored against the original image of the first seed: the score of a completely different but valid picture.

The Verify tab shows it as the row "Original, other seed (floor)" and as "(floor x)" next to the means. Close to 1.0
means the same picture; at or below the floor means the mix made a different take, which is not by itself worse quality:
look at the images. Cost: one more image per verify seed.

## w6a8

w6a8 stores 6-bit weights and runs them through ComfyUI's int8 multiply. It takes about 0.78 bytes per weight
(int8 about 1.0, nvfp4 about 0.56). It is a little slower than int8. Like int8 it runs on RTX 20-series
and newer, while fast nvfp4 needs RTX 50-series.

It helps when a mix has to be smaller than int8 and some layers lose too much in nvfp4: those can go to w6a8. The
optimizer uses it only where the report measured it, and drops it when the mix without it scores as well or better.
A layer can use w6a8 when its input width is a multiple of 256 and at most 17408, and it has at least 64 rows.

New jobs measure it by default. With three formats the model-output test takes about 50% longer than with two. To
switch it off, untick w6a8 on the **New job** page (**Test scenes**, **Advanced**), or leave `"w6a8"` out of `measure.formats`. A job without
`measure.formats` measures int8 and nvfp4 only.

Measured with FLUX.2 klein 4B (1024x1024, 4 steps, RTX PRO 6000, 6 prompts, 12 images each). SSIM and LPIPS compare
with the original's images; the original with other seeds scores 0.446 and 0.536.

<details>
<summary>The measured numbers</summary>

| Model | File | Step | SSIM | LPIPS |
| --- | --- | --- | --- | --- |
| Original (bf16) | 7.75 GB | 110 ms | | |
| All int8 | 4.07 GB | 83 ms | 0.960 | 0.025 |
| All w6a8 | 3.27 GB | 90 ms | 0.934 | 0.045 |
| All nvfp4 | 2.46 GB | 71 ms | 0.764 | 0.210 |
| Mix int8 + nvfp4, speed priority 25% (default) | 3.27 GB | 75 ms | 0.857 | 0.106 |
| Mix with w6a8, speed priority 25% (default) | 3.27 GB | 77 ms | 0.864 | 0.098 |
| Mix int8 + nvfp4, speed priority 0% | 3.26 GB | 76 ms | 0.856 | 0.107 |
| Mix with w6a8, speed priority 0% | 3.26 GB | 89 ms | 0.925 | 0.050 |
| Mix int8 + nvfp4, speed priority 25% (default) | 2.86 GB | 73 ms | 0.819 | 0.143 |
| Mix with w6a8, speed priority 25% (default) | 2.86 GB | 75 ms | 0.850 | 0.109 |
| Mix int8 + nvfp4, speed priority 0% | 2.83 GB | 73 ms | 0.809 | 0.155 |
| Mix with w6a8, speed priority 0% | 2.85 GB | 79 ms | 0.848 | 0.110 |

</details>

**Set Speed priority to 0% when quality matters more than speed**, above all for a size near the all-w6a8 one: any
higher value makes the optimizer prefer the faster nvfp4. This is one model on one card; other models and cards differ.

## Two error scores: layer output and model output

`measure` scores each layer by how much its own output changes when quantized (`rel_mse`, the **layer score**). The
optional **model-output test** also measures how much the whole model's output changes when only one group of
layers is quantized (`model_mse`, the **model score**): one extra model evaluation per group, format and sampled
step, run at the end of calibration with the model still loaded.

```json
"measure": { "formats": ["int8_convrot", "w6a8", "nvfp4"], "benchmark": true,
             "sensitivity": { "enabled": true, "granularity": "group", "steps": 4, "runs": 1 } }
```

<details>
<summary>Settings, and what the test costs and gains</summary>

`group` measures each attention and each MLP of a block separately (`blocks.5.attn`, `double_blocks.0.img_mlp`);
`linear` every layer alone (slow); `block` whole blocks. `--dry-run` shows the number of extra evaluations for a local
model, and the vast.ai estimate includes them. When the report has model scores, the dashboard uses them by default
("Error score" switch in the Optimize card); each score has its own error budget, because the units differ.

`build` targets of kind `vram_target` take `"metric": "auto" | "layer" | "model"` the same way.

The Job Builder turns the test on by default since a check on FLUX.2 Klein 9B (2026-12-18, RTX 5060 Ti, 7 GB mixes, 12
seeds): the mix chosen with the model score was closer to the original than the layer score's mix on 10 of 12 seeds
(mean SSIM 0.832 against 0.804; LPIPS 0.100 against 0.122; the different-seed floor was 0.477), at the same size and
speed.

It costs time: its 640 extra evaluations took 33 minutes, so calibration took 44 minutes instead of about 11.

</details>

Layers the workflow never ran during sampling (a text refiner that runs once per run, for example) are measured
on made-up inputs (`error_source: "synthetic"`). The dashboard marks them with a dashed outline and `~`, and the
optimizer keeps them off w6a8 and nvfp4 unless you pin them or turn on "Allow w6a8 and nvfp4 on layers measured on
made-up inputs" ("Allow nvfp4 on ..." for a report without w6a8).

## Removing transformer blocks

Quantization keeps every block and stores it smaller. Some models also work with fewer blocks: MiniMax H3-Tiny, for
example, is MiniMax H3 without 8 of its 50 blocks and without any retraining. Each block that goes makes the file
smaller and every sampling step shorter. Which blocks a model can spare differs per model, so measure first:

1. **Find the blocks.** `python -m mqo depth job.json` runs the job's workflow and, at a few sampling steps, runs the
   model again with one block skipped at a time.
   - Then it skips the least important 2, 4, 6 ... blocks together, plus any set you name. Everything is compared with
     the full model at the same step, on prompts and seeds the single-block runs did not use when the job has enough of
     them.
   - It prints a table and writes `depth.json`. Nothing is changed on disk. Example job:
     `examples/minimax-h3-ref2va/depth_job.json`.
2. **Write the smaller model.** `python -m mqo blocks prune model.safetensors --drop 6-11,13,15 --out smaller.safetensors`
   copies the file without those blocks and renumbers the rest. Weights are copied byte for byte, so int8, w6a8, nvfp4 and
   mixed files work as they are. The source is only read, and an existing output file is never replaced. ComfyUI's
   stock loader opens the result.
3. **Fit your LoRAs.** A LoRA made for the full model would land on the wrong blocks. `python -m mqo blocks lora
   my_lora.safetensors --model smaller.safetensors --out my_lora_smaller.safetensors` renumbers it and leaves out the
   parts for blocks that are gone. ComfyUI also accepts a LoRA that was not fitted, and only mentions unused keys in its
   console, so the mistake is easy to miss.
4. **Look at real renders** before you keep it, for example with a `compare` job (next section); a model's `set` gives
   it its own fitted LoRA there. The score of the block test says how much one step changes, not how the finished
   picture, face or sound looks.

In the app these are the goals **Find removable blocks**, **Remove blocks** and **Fit a LoRA** on the **New job** page.

`balanced` ranks blocks by their average effect over the model's outputs (video and sound for MiniMax H3), `careful`
by their worst effect on any one of them. `python -m mqo blocks list model.safetensors` shows the stacks of a model,
how many blocks each has and their size.

<details>
<summary>Good to know: block numbers, where the test runs, and models that are refused</summary>

- Blocks are counted from 0 in the file you give. When you prune an already pruned file, use its own numbers.
- The block test always runs on this PC, also for a job with `"target": "vast"`. It uses the GPU of
  `local.cuda_device`; without that setting it runs on the CPU, which is far too slow for a real model.
- The VRAM ComfyUI shows may not drop: it fills a card with as much of the model as fits. A smaller file means less
  is streamed from RAM.
- Some models are refused, because ComfyUI expects a fixed number of blocks (Stable Diffusion 3, HiDream, OmniGen2,
  Mochi and others) or uses block numbers for something else (Chroma, Wan VACE and others).

</details>

### MiniMax H3, measured

The int8 reference-to-video file on 2026-12-28, 832x480, 124 frames, on an RTX PRO 6000 (one step of the full model:
1.98 s), with four scenes: 20 steps with one seed each, and 4 steps with the turbo LoRA fitted to each file and three
seeds each (one for 16 blocks).

| Removed blocks | File | Speed per step | 20 steps | 4 steps, turbo |
| --- | --- | --- | --- | --- |
| none | 20.97 GB | 1.00x | | |
| 8: `6,8-11,13,15,16` | 17.87 GB | 1.19x | No loss seen | No loss seen in the picture; a quieter background in one scene |
| 10: `6-11,13,15,16,23` | 17.10 GB | 1.25x | No loss seen | Less camera movement, more smearing in busy scenes |
| 12: `4,6-11,13,15,16,23,24` | 16.32 GB | 1.31x | The action scene followed the prompt less well | As with 10 |
| 16: `4,6-11,13,15,16,18,20-24` | 14.77 GB | 1.47x | Prompt not followed in the action scene | Noisy textures and body errors |

So 10 blocks suit 20 steps, and 8 suit the turbo LoRA. This was judged from stills of every clip, a speech recogniser
(it understood the spoken sentence in all of them; one word differed, once) and measured motion and sound level. With 10
blocks and turbo, 11 of 12 clips moved less than the full model's, by 11% in the median; with 8 there was no such shift.
The clips are not copies of the full model's: the same seed gives another take, as a different seed would.

The test picked 7 of the 8 blocks that H3-Tiny leaves out. A finetune of H3 has the same blocks, but it may miss others:
test it before you rely on this list.

## Comparing several models on video

A job with a `compare` block (example: `examples/minimax-h3-ref2va/compare_job.json`) renders the same scenes with
several models, one at a time, saves video, audio and three stills per clip, and measures every model against the first
one (SSIM, PSNR, LPIPS, motion, sharpness, audio spectral distance), plus a noise floor from rendering one baseline
scene twice (`repeat_baseline_scene`) and a different-seed floor from rendering one baseline scene at another seed
(`floor_scene`, `floor_seed`).

A 2-step trial of every model runs first so a broken model fails early. Results: `compare.json` (rewritten after each
model) and `compare/<tag>/`; see `docs/CONTRACTS.md`. It does no calibration and writes no `report.json`.

## Tests

CPU only (the tests hide the GPUs themselves), no network. The app's tests (`tests/test_app.py`) start stand-in
jobs instead of mqo. In PowerShell:

```powershell
cd "path\to\RulZ Model Quantization Optimizer"
C:\ai\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
node --test tests/dashboard_optimizer.test.js   # dashboard optimizer
node --test tests/dashboard_verify.test.js      # dashboard verify tab and job builder
node --test tests/tools_bridge.test.js         # the app's bridge to the dashboard
```

The tests use ComfyUI from `C:/ai/ComfyUI` (Linux: `~/ComfyUI`); set `MQO_COMFY_ROOT` for another folder.
`tests/test_vast_machines.py` needs `pytest`, which the ComfyUI venv may not have; it is then skipped. Run it with a
Python that has it: `python -m pytest tests/test_vast_machines.py`.

## Limits

- A few layers are never w6a8 or nvfp4, not even with a pin, because ComfyUI recognises the model by their width and
  both formats store it narrower: two kinds in SD / SDXL models and one in CogVideoX (the names are in
  `docs/CONTRACTS.md`).
  - They can be int8. Versions before 0.4.1 allowed it, and ComfyUI answered "Could not detect model type" for the SDXL
    file.
  - A `report.json` from then still works; a recipe that puts such a layer in nvfp4 is refused, so save the mix again
    from its report.
- The per-layer error sum is a ranking aid, not an exact prediction; `verify` measures the real result. The same
  holds for the model score: its square root assumes the groups' errors add up independently.
- The model-output test reads the quantized weights from the model file, so a LoRA in the workflow is counted as
  part of the error, and it measures only the first sampling pass of the workflow.
- The CUDA code paths (real quantized kernels, timing, VRAM) need a GPU test run before you trust speed numbers.
- `baseline_step_ms` needs `measure.benchmark`. If every calibration timestep is a capture group
  (`timestep_samples >= steps`) the engine times one extra run without capture. If the model did not
  fit in VRAM, the baseline probably includes RAM-to-VRAM streaming (`baseline_offloaded_bytes` and a report
  note say so), so the estimate for a mix that fits is probably pessimistic.
- Calibration needs the loader to keep state-dict key names (with a common prefix). Models
  whose loader renames keys get low hook coverage, and the run stops with an error unless
  `calibration.allow_low_coverage` is set.
