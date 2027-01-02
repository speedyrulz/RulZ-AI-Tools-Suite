<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <img src="assets/logo.png" alt="Rulz" width="420">
  </picture>
</p>

# RulZ AI Trainer

A simple diffusion-model LoRA trainer with a WebUI. The supported models are below; the *details* links lead to
each model's section.

**Image models**

| Model | Size, maker, licence | What you can train | Good to know |
|---|---|---|---|
| **MOSS-Image** | 5B single-stream DiT, OpenMOSS | LoRAs on the **Base** and **SFT** checkpoints | Loads directly in ComfyUI with the standard *Load LoRA* node |
| **Bria FIBO 2.0** ([details](#fibo-20-bria-training-on-dev-using-the-lora-on-edit-turbo)) | 8B | Train on dev, use on Edit Turbo | Loads in diffusers, not ComfyUI. Edit training (since 4.22.0) is not yet tested on the real model |
| **Krea 2** ([details](#krea-2-training-on-raw-using-the-lora-on-turbo)) | 12B | Train on Raw, use on Turbo |  |
| **Qwen-Image 2.1** ([details](#qwen-image-21)) | 7B | Text-to-image LoRAs, with Fizgig's training adapter | One 16 GB card |
| **FLUX 3 Klein** ([details](#flux-3-klein)) | 5.5B, Black Forest Labs | Train on Base, use on Base or the 16-step distilled Klein | One 16 GB card in int8 or bf16 |
| **FLUX.2 Klein 9B** ([details](#flux2-klein-9b)) | 9B, Black Forest Labs | Text-to-image LoRAs: train on Base, use on Base or the 4-step distilled Klein |  |
| **FLUX.2 Klein 4B** ([details](#flux2-klein-4b)) | 4B, Black Forest Labs, Apache 2.0, not gated | The 9B's loaders and LoRA format, with the Qwen3-4B text encoder | 7.75 GB in bf16; its own model entry |
| **Z-Image** ([details](#z-image)) | 6.15B, Tongyi-MAI, Apache 2.0, not gated | LoRAs and full fine-tunes for Base and the 8-step Turbo, with a training adapter for Turbo | 12 GB cards with block swap |
| **Anima** and the community's **Anima 2.9B** ([details](#anima)) | 2B anime and illustration model, CircleStone Labs, non-commercial licence, not gated | LoRAs, previews on Anima Turbo, saved in kohya's format for ComfyUI | From 8 GB cards. Not yet run on the real model |
| **Ostris MGIT** ([details](#ostris-mgit-experimental-preview)) | Ostris' MaskGIT picture model, Apache-2.0, not gated | LoRAs on a preview whose weights will change | Experimental. One 17 GB file, ComfyUI nodes needed |
| **Ideogram 4** ([details](#ideogram-4)) | 9.3B, non-commercial license | LoRAs from the fp8 release; plain captions (wrapped into JSON) or structured JSON ones | One 16 GB card. The character setup is taken from community reports |
| **Ideogram 4.6** ([details](#ideogram-46)) | 9.3B, gated, non-commercial licence | Text-to-image LoRAs from the gated Comfy files; plain captions as written or JSON ones | int8 (9.6 GB) trains on one 16 GB card. 12-step previews without guidance. The Fizgig-style starting values are not tested here yet |
| **P-H3-Image** ([details](#p-h3-image)) | 33B, PrunaAI | Text-to-image LoRAs for PrunaAI's 8-step, guidance-free H3 image model, with ostris' P-H3-Image training adapter | Experimental. Two 16 GB cards or one with block swap |
| **MiniMax-H3-Image** ([details](#minimax-h3-image)) | 33B, MiniMax | Text-to-image LoRAs for MiniMax's own 6-step, guidance-free image model (4 to 20 MP), with Fizgig's MiniMax-H3-Image training adapter | Experimental. Two 16 GB cards or one with block swap |
| **SDXL** ([details](#sdxl)) | 2.6B UNet, Stability AI; also Illustrious, Pony, NoobAI and other SDXL fine-tunes | LoRAs on the UNet from a Hugging Face folder or one all-in-one checkpoint, saved in kohya's format for ComfyUI | Not yet run on the real model |

**Video models** (all experimental)

| Model | Size, maker, licence | What you can train | Good to know |
|---|---|---|---|
| **MiniMax H3** ([details](#minimax-h3), [video clips](#video-clip-training-pan-2-minimax-h3)) | 33B video + audio | LoRAs for H3 video generation from pictures (one-frame, as musubi-tuner trains them) and video clips, with clip samples and probes | Two 16 GB cards or one with block swap. Clips with sound and plain sound recordings can teach a voice (experimental, not tested on the real weights) |
| **PAN 2** ([details](#pan-2), [video clips](#video-clip-training-pan-2-minimax-h3)) | 29B, IFM | LoRAs on still images as one-frame videos and on video clips, for PAN 2 video generation | The LoRA loads in a ComfyUI build with PAN 2 support |
| **Wan 2.2 TI2V-5B** ([details](#wan-22-ti2v-5b-text-to-video-loras-since-4250)) | 5B, Wan-AI, Apache-2.0, not gated | Text-to-video LoRAs on still images as one-frame videos and on video clips, saved in ComfyUI's format | Not yet tested on the real model or in ComfyUI |
| **Wan 2.2 A14B** ([details](#wan-22-a14b-since-4270)) | `Wan 2.2 T2V-A14B` and `Wan 2.2 I2V-A14B`, two 14B experts, Wan-AI, Apache-2.0, not gated | Text-to-video and image-to-video LoRAs on stills and video clips (4k + 1 frames at 16 fps) | Saves a `_high_noise` / `_low_noise` LoRA pair in ComfyUI's format. Not yet tested on the real models or in ComfyUI |
| **LTX-2.3** ([details](#ltx-23-text-to-video-loras-with-sound-since-4260)) | 22B audio-video, Lightricks, LTX-2 Community License | Text-to-video LoRAs with sound on stills and video clips (8k + 1 frames at 24 fps), saved in Lightricks' format for ComfyUI | Not yet tested on the real model or in ComfyUI |
| **LTX-2.5** ([details](#ltx-25-since-4260)) | 22B audio-video, Lightricks, gated, LTX-2.x Community License | Text-to-video LoRAs with sound from `Lightricks/LTX-2.5-Diffusers` (`model_source: hf`) on stills and video clips (8k + 1 frames at 24 fps), saved in Lightricks' format for ComfyUI | Never run on the real model |

| Train, Guided | A run's page |
| --- | --- |
| ![Train, Guided: the path of steps, the goal tiles and the Your run ticket](docs/screenshots/09-new-ui-guided.png) | ![A run's page: the progress band above the newest pictures](docs/screenshots/11-new-ui-run-page.png) |

| Runs | Train, All settings |
| --- | --- |
| ![The left rail beside the Runs list](docs/screenshots/08-new-ui-rail.png) | ![Train, All settings: the section strip and the setting tiles](docs/screenshots/10-new-ui-all-settings.png) |

The classic UI, still there at `/classic`:

| Dark | Light |
| --- | --- |
| ![The Train tab in the dark look](docs/screenshots/01-train-dark.png) | ![The Train tab in the light look](docs/screenshots/02-train-light.png) |

| Wizard: which model | Monitor | First visit |
| --- | --- | --- |
| ![The wizard's model step: a card per model with its download size and GPU needs](docs/screenshots/03-wizard-model.png) | ![The Monitor tab](docs/screenshots/04-monitor.png) | ![Choose your look](docs/screenshots/05-choose-your-look.png) |

## Install

**Requirements:** Python 3.10+ (`install.bat` asks for 3.10 to 3.12), a CUDA build of PyTorch 2.9+, diffusers 0.41+ and
transformers 5.14.1+ (`requirements.txt`; Qwen3.5 support needs 5.3 or newer).

**Windows**

1. Double-click `install.bat`. It creates `venv\`, installs CUDA PyTorch (cu130 by default) and the requirements.
2. Double-click `run_webui.bat` to start the UI and open it in your browser (optional first argument: port).

For another PyTorch build, pass its index URL as the first argument, e.g.
`install.bat https://download.pytorch.org/whl/cu128`.

<details><summary>Windows: the tray icon, Quit, and running it in a console</summary>

- Since 4.110.0 the WebUI runs with an icon in the system tray (notification area) instead of a console window on the
  taskbar.
- Right-click the icon for **Open in browser**, **Open log** (`logs\webui.log`) and **Quit**.
- Quit asks first while a training run, a LoRA test, a send to a vast.ai instance or a render on this PC that this
  WebUI started is still running, then stops the WebUI and everything it started. A run picked up from an earlier
  WebUI is not stopped by Quit.
- Starting it again while it runs opens the browser instead of a second copy.
- To run it in a console as before, add `--console` (`run_webui.bat 7870 --console`), set `RULZ_CONSOLE=1`, or turn on
  **Show console window** on its page in the RulZ AI Tools Suite launcher. An install from before 4.110.0 keeps the
  console until it is updated.

</details>

**Linux**

1. `./install.sh` does the same (`venv/`, cu128 PyTorch wheels by default). Pass another index URL as the first
   argument, or `system` to keep an already installed torch.
2. `./run_webui.sh [port] [host]` starts the UI.

**Manual**

```bash
pip install "torch>=2.9" torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/fix_onnxruntime.py   # keeps the GPU build of onnxruntime: face scoring needs it
```

Cloud GPUs: see [Running on vast.ai](#running-on-vastai) and [Running on Google Colab](#running-on-google-colab).

**Windows with an NVIDIA card: training suddenly several times slower.** The driver can let a run that no longer fits
the card spill into system RAM instead of failing. To turn that off: NVIDIA Control Panel, *Manage 3D settings*,
**Global Settings**, *CUDA - Sysmem Fallback Policy* = **Prefer No Sysmem Fallback**, Apply, then restart the WebUI.

<details><summary>More about the slowdown, and the warning about it</summary>

- The driver spills into system RAM ("shared GPU memory" in Task Manager's GPU page). Nothing crashes; steps just take
  several times as long.
- It often starts after a driver or Windows update, which turn the setting back on.
- Use Global Settings, not Program Settings: `venv\Scripts\python.exe` only starts the Python that `venv\` was made
  from, so a per-program setting on it never reaches the process that uses the GPU.
- With the fallback off, a run too large for the card stops with an out-of-memory error instead of crawling: lower the
  memory it needs (`block_swap`, a smaller resolution or rank) and start it again.
- From Fizgig's notes of 11 November 2026, where people went from 10-15 s a step back to about 2.5; not measured here.

The training log and the Monitor now warn when steps slow down:

- What is compared: the cost of a step per latent element, against the fastest it has been in this run, at 1.6x and at
  3x (each said once; a resolution step-up starts a new baseline).
- The message names this spill as the usual cause on Windows.
- It can also go to your notification channels (*A run on this PC is getting slower*, off until you tick it).
- Off in races. After Fizgig.

</details>

**Old NVIDIA drivers.** A CUDA build of PyTorch newer than the driver supports installs without error and then sees
no GPU. Without an index URL, both installers pick a build your driver runs.

<details><summary>How the installers pick the build, and a box without a display</summary>

- Without an index URL, both installers read the CUDA version the driver supports from `nvidia-smi`
  (`scripts/torch_index.py`; newer drivers print it as "CUDA UMD Version") and install the newest of cu130, cu128 and
  cu126 it runs, never newer than their default, with a warning to update the driver (after OneTrainer).
- On a headless box (no display) the WebUI has no native Browse dialogs: Browse opens a browser of that machine's
  files inside the page instead, and datasets can be uploaded on the Dataset tab.

</details>

**No telemetry.** Usage reports of onnxruntime and Hugging Face's libraries are switched off.

<details><summary>Telemetry and download settings</summary>

- Importing RulZ AI Trainer sets `ORT_DISABLE_TELEMETRY=1` and `HF_HUB_DISABLE_TELEMETRY=1` before anything loads
  onnxruntime or Hugging Face's libraries, so the WebUI and every job it starts inherit them, and it calls
  onnxruntime's own switch on Windows where InsightFace loads. onnxruntime's Linux builds from 1.29 otherwise report a
  device ID and machine details to Microsoft (found by Fizgig).
- A value you set yourself wins.
- **Downloads.** Hugging Face's hf_xet raises its parallel connections up to 64 while a model file downloads, which
  saturates a home connection; RulZ AI Trainer sets `HF_XET_FIXED_DOWNLOAD_CONCURRENCY=8` (found by OneTrainer), which
  still fills a fast link.
  - Set the variable yourself for another number.
- **An expired Hugging Face login.** Hugging Face refuses an expired or revoked login even for a public model. The
  trainer then downloads once more without it and says so once in the log (after Fizgig). Gated and private repos still
  need a login that works: the run stops and says to log in again (`hf auth login`, or a new `HF_TOKEN`).

</details>

## Run the WebUI

```bash
python webui.py --port 7870
```

Open http://127.0.0.1:7870.

**The new UI is the default (since 5.0.0).** http://127.0.0.1:7870 opens it (its own address is
http://127.0.0.1:7870/app/). It has five places: Train, Runs, Compare, Datasets and GPUs, in a left rail with the live
run and the light/dark switch.

- **The classic UI** moved to http://127.0.0.1:7870/classic: **Open the classic UI** in the new UI's gear menu goes
  there, and **Back to the new UI** in the classic header returns. It works exactly as before.
- **Runs, datasets, the queue and saved configs are the same in both.**
- **Other names for this PC.** The Trainer, the classic UI included, answers only to `localhost`, IP addresses, this
  PC's short name and, when the trainer was started with `--tailscale`, its Tailscale name. If you reach it through
  another name (a reverse proxy, `mypc.fritz.box`, your own `tailscale serve`), add that name to the
  environment variable `RULZ_ALLOWED_HOSTS` (comma-separated) and restart it; without it, that name gets an error page.
- **For developers:** its rules are in [docs/new-ui-contract.md](docs/new-ui-contract.md).

**What changed in the new UI, version by version.** It was a preview from 4.72.0 to 4.170. Newest first:

<details><summary>Changes 4.140.0 to 4.151.0</summary>

- **4.151.0:** the charts of a run on vast.ai can go **by Time** as well as by Steps: the run's training time (its
  clock) now reaches the run page (it was left out, so *Charts by Time* drew nothing and said "The loss chart appears
  when the run starts.").
  - A run that truly has no training time recorded now says so in Time mode, and to switch the charts to Steps.
- **4.149.0:** each "every N" setting has **its own Steps / Epochs choice**, in place of the one *Count saves, samples
  and probes in* for all of them: *Save every N* (`save_every_unit`), *State every N* (`save_state_every_unit`),
  *Sample every N* (`sample_every_unit`), *Probe every N* (`probe_every_unit`) and, new, the training maps' *Every N*
  (`training_maps_every_unit`) and *Region sweep every N* (`region_sweep_every_unit`, which counts epochs by default,
  as before).
  - In the new UI the choice is two buttons inside the setting's tile; on the classic page a *Counted in* list beside
    the box.
  - A config, draft or recipe from before keeps working: its one `every_unit` becomes each interval's unit (the
    training maps stay in steps and the region sweeps in epochs, as they were).
  - An instance whose Trainer is older than 4.149.0 does not know the new names: a run that counts an interval in a
    unit such a Trainer would not is refused there with "update it first", never started counting the wrong thing.
  - On **Runs**, runs on vast.ai can be ticked too, so *Tick all* and **Remove** clear them with the rest: they are
    forgotten 50 at a time (the files you downloaded stay unless *Also delete the files* is ticked; nothing on an
    instance is touched); a run whose instance is gone counts as ended.
  - A downloaded vast.ai run removed from the list no longer comes straight back as its Fleet's row ("Instance gone"),
    and one removed while its instance is still up stays out when the Fleet records it again.
  - A run on vast.ai cannot be compared until it is downloaded, so Compare says to untick it. And on a vast.ai run's
    page the line "The next look at the instance is queued." no longer pushes the page down and back up each time it
    comes and goes: its place is kept.
- **4.148.0:** a **FLUX.2 Klein** full fine-tune is recommended 2e-6 (was 1e-5), after the community logs of 4.146.0:
  a Klein fine-tune learned at 1e-6 and failed at 1e-5.
- **4.147.0:** the **character** set-up was checked against the community logs of 4.146.0 (runs people trained and
  showed results for).
  - Most defaults held up, the measured ones included; three changed: **Ideogram 4.6** trains a character at rank 128
    with plain AdamW at 1e-5 and 1024 px for 4000-7000 steps (was rank 16, AdamW8bit 1e-4, 512 + 768 px; a card under
    22 GB keeps AdamW8bit), and **Z-Image Base** at 2e-4, the top of Fizgig's 1e-4 to 2e-4 range (at least eight
    trainers found 1e-4 never locked a face on).
  - The reasons also say what the community found on H3 (Ref2VA learned a face far better than FL2VA; photos teach the
    face, clips the voice), FLUX 3 Klein (weaker identity than FLUX.2 Klein), Krea 2's OFT (one trainer found it
    breaks Turbo) and Qwen-Image 2.1's buckets. Not measured in RulZ AI Trainer.
- **4.146.0:** the **Style** and **Object** set-ups (the Wizard, Guided and the built-in recipes) follow what the
  training community reported for styles and objects in its Discord channels: a **style's steps** now stay where
  people kept their style checkpoints on each model (Krea 2 1000-1500, MOSS-Image 1000-2000, FIBO 2 400-800, Z-Image
  Turbo up to 2500, LTX up to 10000 ...), Ideogram 4 starts a style and an object at 5e-5, a Z-Image Base and an
  LTX-2.3 style train at rank 64, and the reasons say what was found (and for objects, mostly what failed).
  - Not measured in RulZ AI Trainer; see "Style and object goals" below.
- **4.145.0:** the new UI's **Guided** path was gone over as someone opening it for the first time would see it, from
  an empty draft to Start (the third part of the overhaul's last phase).
  - What holds the run back now reads as **one line that says what to do, with a link to the place that puts it
    right**.
  - With no dataset the ticket used to list three errors in the classic UI's words ("Dataset folder not found: (none
    picked)", a setting's internal name, "Photos page"); it now reads "No dataset picked yet. Add or tick one under
    Dataset." with **Go to Dataset**, in the list of issues and over the Start button.
  - The check's own words are kept, folded under **What the check said**.
  - The same goes for a run already going (**Open Runs**), a missing regularisation folder or model file (the link
    opens that setting), no reference pictures (**Go to Likeness**), no pictures or no captions (**Open Datasets**); a
    cause the page does not know is printed as it came.
  - With no dataset on the PC at all, the Dataset step says how to get one and links to the Datasets page.
  - Smaller ones: a message at the bottom right no longer opens over the ticket's Start button; a recommendation reads
    "Now 0.25 MP" instead of "Now 1 item"; *Your changes* names the dataset's folder; the model list is labelled
    "Model"; the estimates' long explanation is folded under *How this is worked out*; and the Help panel's topic is
    **Guided setup**, written from the steps as they are drawn.
- **4.144.0:** the new UI is easier to use **with the keyboard and with a screen reader** (the second part of the
  overhaul's last phase).
  - The **focus ring** is two screen pixels thick again at every page size: since the page was drawn at 90% it had
    been one.
  - The first press of Tab shows **Skip to the page**, which jumps past the rail to the page itself. With **reduce
    motion** on in your system or browser nothing fades, slides, turns or pulses; a busy ring or bar stays drawn,
    still.
  - For a screen reader: a table or summary that scrolls by itself can be reached and scrolled with the keys, Runs and
    Compare keep their heading on a phone, the cards of Guided are headed one level under the page, a picture's button
    says the score or the word printed on it, and a search with no result says so outside the list of results.
- **4.143.0:** the new UI has had its **light theme** gone over, screen by screen (the first part of the overhaul's
  last phase).
  - The words an empty field shows are dark enough to read in light. Every field, drop-down and search box has a
    clearer outline, in dark as well, so it can be told from the page around it.
  - A red button that cannot be pressed now keeps a label you can read (it was white on a faded red), and a greyed
    entry in a menu no longer greys the line under it that says why it is off.
  - Smaller ones: a link under the pointer, the label of a setting that does not apply now, and the red button under
    the pointer in dark all reach the 4.5:1 the plan asks for.
  - And a run at step 399 of 400 reads **99%**, not 100%: it says 100% only when it is done.
- **4.142.0:** the new UI is drawn at **90%** until you choose another size in **Settings > Display > Page size** (it
  was 100%; a size you chose before is kept, and 100% can be chosen like any other).
  - An instance card on the GPUs page whose instance is **not on the account** any more (destroyed, or the rental
    ended) says why it is still listed and has a **Remove from this list** button (only once your account was read
    without an error well after the instance joined the Fleet; until then the card keeps the plain *Remove from the
    Fleet* in its menu).
  - The card's **...** menu had never shown two of its entries, *Favorite this machine* and *Remove from the Fleet*:
    each was drawn as a dividing line only, so an instance could not be taken out of the Fleet from the new UI; both
    are there now.
  - And a vast.ai run no longer stays **Running** with **Instance gone** on the Runs page for good: a run on record as
    running whose instance is out of the Fleet, or gone, had nothing looking at it any more, while *Forget* and
    *Remove with downloaded files* refuse a run that is still going.
  - Such a run is now listed as stopped and can be forgotten or removed; one already stuck is put right the next time
    the list is read.
  - A chart's hover line and tooltip are under the mouse at every page size: below 100% they landed to the left of it,
    further the smaller the page.
- **4.141.0:** Resolution step-up can follow the held-out photos instead of the likeness probes: the switch *Step up
  on the held-out photos* in its block (`step_up_holdout`, experimental, not tried on a real GPU yet).
  - See "Training resolutions and resolution step-up" below.
- **4.140.0:** a job name that is taken no longer stops a run: the run is numbered.
  - *Start*, *Add to queue* and *Send to vast.ai* give it the next free name (`my_lora_001`, `my_lora_002`, ...) and
    say so, where they used to refuse it ("... already exists and holds an earlier run's files: pick a new job name").
  - The earlier run's folder is never written into; see **One name, one run** below.

</details>

<details><summary>Changes 4.130.0 to 4.139.0</summary>

- **4.139.0:** the new UI leaves more of a phone's screen to the page.
  - In All settings on the Train page the title, the Guided / All settings switch and the search box scroll away with
    the settings (they stayed put, so with two GPUs only about a quarter of the screen scrolled).
  - The GPUs and memory under the top bar are one line ("VRAM 0.0/16 · 1.2/16 GB · Mem 20/96 GB"); tap it for every
    GPU's own line, and the browser remembers that it is open.
  - The Start bar is lower, and the Runs list scrolls its filters away with the runs. Nothing changed in a wider
    window.
- **4.138.0:** the new UI has seven changes asked for while testing it.
  - **Settings > Display > Page size** draws the whole page at 75 to 110% (the RulZ design guide's range, since
    4.150.0; it was 50 to 100%), in this browser only (90% until you choose, since 4.142.0): smaller shows more at
    once on a large monitor, like the browser's own zoom, and the page comes up at that size from its first moment.
  - A run's **Pictures** tab has a **Picture size** slider (100 to 640 px a tile; it replaces "Pictures per row"), and
    a picture that is not square is shown whole instead of being cut to a square.
  - Every card of a run's page (Overview, Charts, Pictures, LoRA files, Settings) has a small arrow beside its title
    that folds the card away; a folded card stays folded on every run until you open it.
  - The run's progress says how long it has trained beside the time left ("12 min elapsed, 1 h 42 min left").
  - In **LoRA files** the best files now show their step and likeness (read from the file itself) and say which best
    they are (Best, Best face, Best body, Best held-out); a run on a vast.ai instance shows the likeness of its step
    files too.
  - The **Timestep switches at a Lookahead pull** settings moved from Training > Optimizer to Training > Timesteps and
    noise, and say that they need Lookahead on and whether it is on now.
  - On the **GPUs** page an instance's card says which run is being sent to it and which step the send is on ("Step 6
    of 8: Upload the datasets, 212 of 540 MB") in place of "No run going.", and the steps of every send are listed
    above the cards; the progress bars on those cards show their fill (they were empty).
- **4.137.0:** the Remove dialog on the Runs page has a tick box, **Also delete the files of these runs**.
  - It is off until you tick it.
  - Ticked, the dialog first says what would go: how many job folders and how large they are together, that the
    trained LoRA files, the pictures, the saved training state and the logs are in them, and whether they go to the
    Recycle Bin or are deleted for good (Windows also deletes a folder for good when it is larger than the Recycle
    Bin's limit).
  - Only a run's own job folder inside the runs folders is deleted. A run that is running or waiting in the queue, a
    folder that holds other job folders, a link, and the downloaded files of a vast.ai run are kept, with the reason.
    A LoRA you copied somewhere else (ComfyUI, an upload) is not touched.
  - A run whose files could not be deleted stays in the list. The buttons of the dialogs opened from **Config** on the
    Train page (Save as a config file, Load, Save as a recipe) fit again: Cancel was pushed off the dialog's left
    edge.
- **4.136.1:** **Remove** on the Runs page works on every run you tick.
  - Before, a run that is only a job folder (no saved record) made the server refuse the whole request, so nothing was
    removed; and a removed run came back, as a folder row at once or as an "imported" run at the next start.
  - Now a removed run stays out of the list (the classic Previous Runs tab's Remove too): its job folder and files are
    not touched, it shows again when a new run is trained in that folder, and **Import old runs** brings back every
    run whose folder is still there.
  - A ticked run that is running stays and the dialog says so, and more than 500 runs can go at once. The **Add a
    training dataset** menu under the face and body reference boxes is no longer cut off at its left edge.
- **4.136.0:** the rest of the new UI is at the scale of 4.133.0 too: **Settings**, the **Help** panel, **search**,
  the first-run guide, the picture viewer, the toasts and every dialog.
  - No style sheet of the new UI sets a text size of its own any more, so nothing is under 14 px anywhere, the phone's
    bottom bar and the narrow rail included (their names and counts were 11 and 12 px).
  - The small icon button (a setting's (i), an instance's **...** menu, the small buttons of Compare, Datasets, the
    charts and the toasts) is 40 px to press instead of 28 px, and the first-run guide shows Guided's three pictures
    on the step that tells Guided from All settings.
  - One keyboard fault went with it: in the picture viewer the Tab key left the viewer for the page hidden under it;
    it stays inside now, as in every dialog.
- **4.135.0:** **Datasets**, **GPUs** (your instances, Rent, Spend, Automation), **Send to vast.ai** and the folder
  browser are at the scale of 4.133.0 too: a dataset's card shows its first pictures 120 px high (64 before), no text
  is under 14 px, and the Send dialog's parts stand apart under larger headings.
  - Two faults went with it: the GPUs page had worn a stray border and fill since 4.131.0, and the folder browser's
    list was cut off at the right edge of its dialog.
- **4.134.0:** **Compare**, **Blind compare**, **Your votes** and **Test LoRAs** are at the scale of 4.133.0: no text
  under 14 px, taller charts with larger axis text, wider pictures on a test's page (a column grows up to 320 px when
  the test has few) and larger vote buttons in the blind view.
  - The layout is the same.
- **4.133.0:** a **run's page** opens on a progress band: a ring with the share done, the step and the time left,
  beside tiles for the likeness, face and body, the loss, the learning rate and (when measured) the clarity.
  - Its views (Overview, Pictures, Charts, Training maps, Log, Files, Settings) are a row of buttons with icons, the
    newest pictures and the likeness and loss charts sit under the band, and the **Runs** list shows each run as a row
    with a small ring. Nothing a run reports was dropped.
- **4.132.0:** **All settings** has the eight sections as a **strip of tiles** across the top (icon, name, how many
  settings and how many are yours), each section's groups as **tabs**, and every setting as a **tile** with its hint
  printed under the control, two or three to a row.
  - **Find a setting** at the top opens the search. Small whole numbers have a minus and a plus button, the
    learning-rate schedule is five small curves to pick from, and warm-up steps shows its ramp.
- **4.131.0:** Guided is drawn as a **path of steps** across the top (each step shows its value now, an amber mark
  where something is missing, and a Start flag at the end; press a step to go to it), with a picture for each goal and
  each likeness cover, the recommendations as cards, and the summary as a **Your run** ticket: a tick or an amber mark
  for each part of the run, the estimates, one line that says whether the run is ready, then Start, Add to queue,
  Config and Send to vast.ai.
  - In a window narrower than 1,240 px the ticket is a bar at the bottom that opens as a sheet.

The left rail came with 4.130.0 (a top bar before).

</details>

<details><summary>Changes 4.100.0 to 4.109.0</summary>

- **4.109.0:** a dataset warns when its `control` folder is not set as its control folder, Train shows the
  edit-training note under the datasets, and on a phone the GPU bar shows every GPU without scrolling sideways.
- **4.105.0:** the new UI has everything the classic UI has.
  - Compare's **Test LoRAs** gains **Intruder reduction** (its results go straight into a test); Send's bucket box
    signs in to Hugging Face, lists your buckets, makes a private one and saves your default; **Queue again** can
    queue on the Fleet (a plan of the uploads first, nothing sent before you confirm); the Runs list has **Import old
    runs**; and the Train page's helper buttons sit beside the settings they check: Scan dataset (also in Guided),
    Analyse faces & preview crops, Preview reference faces, Check body references, Preview region maps, Download /
    verify model, Download now and the probe prompt presets.
  - Instance cards have **Open the instance's WebUI**.
  - Every file and folder box has **Browse**, the block setting has one tick box per block with presets, the Training
    settings show the classic readouts and shortcuts (epochs, alpha, clean-end presets, sample size), Guided has
    **Suggest prompts** and the race editor has **Fill a grid** and the race-length line.
  - The GPUs and memory show on every page (in the left rail since 4.130.0), and switching tabs keeps what each page
    showed (an open run or dataset, filters, the list) instead of loading it again.
- **4.104.0:** the new UI runs vast.ai rentals end to end.
  - The **GPUs** page shows this PC, your vast.ai instances (state, price, run, disk, Trainer version), **Rent**
    (offers that fit the run, the shared favorite and ignored machine lists applied), **Spend** and **Automation**
    (the Fleet queue and its rules).
  - **Send to vast.ai** on Train sends the run to an instance you have or one you rent, with a preview of every
    setting that changes on the instance (a run set to train on the CPU trains on the instance's GPU), the uploads,
    the cost and what happens after the run (stop, destroy or leave it; destroy only once every result is downloaded,
    with the newest resume state).
  - Runs on an instance appear in the Runs list and on the run page with live status and log through the Fleet's
    connection, with **Stop run** and **Download now**.
  - Stop instance and Stop run also work from a phone (with a confirm); rent, start, destroy and adding an ssh key
    work only from a browser on this PC, and a destroy asks you to type the instance id.
- **4.103.0:** the new UI has **Datasets**: a list of your dataset folders (create one, add a folder by typing its
  path, add a Hugging Face zip with its password) and a page per dataset, also opened as a side panel from Train's
  Dataset section.
  - The page has the pictures with their captions, which save as you type but never over a caption that changed on
    disk since the page read it (**Use mine** or **Load theirs**); Face ref, Body ref and **Train on this dataset**;
    **Captions in bulk** (find and replace, or add a trigger word, with a preview first and one undo); upload in
    pieces that resume; Copy from a folder; Delete (Recycle Bin where it can, and it says so) and Remove from list;
    **Check** with each finding next to its pictures and near-duplicates you can move out; and the **Look filter**
    (Face on the CPU, Body on the device set in Train, which waits while training, a test or scoring holds the GPU).
  - Moved pictures go to `excluded_by_look` and leave the reference lists; **Move all back** returns them. Folders
    that come only from a loaded setting or run must be added to the list before anything in them is read.
- **4.102.0:** the new UI has **Help**: the manual, rewritten into 67 topics (grouped, with a filter), and a full
  explanation for every setting behind its (i) button (also Guided's **What is this?**).
  - **Ctrl+K** (or the search button) finds settings, runs, places and help topics; it only takes you there and never
    starts or changes anything (a setting the current draft hides says where it is and why).
  - A short **first-run guide** shows once per browser and reopens from Help > Getting started.
  - **Settings > Keys** shows whether the Hugging Face token, the Civitai token and the vast.ai API key are set and
    where from, with **Set** and **Remove** from a browser on this PC only (never on a rented instance); a key's value
    is never shown, and one that comes from an environment variable cannot be removed there.
  - On a phone, Help and search open full screen.
- **4.101.0:** Compare reviews races: a race's **Compare configurations** (Runs menu or Add run) gives one column per
  configuration, dropped ones too, each with its own charts, pictures, settings and files; the winner's column carries
  on past the race.
  - Configurations mix with ordinary runs and other races (up to 12 columns), and a Fleet split race gets **Compare
    all parts**, joined from the Fleet records and from a split id that parts downloaded from now on carry.
  - A configuration's own files work in Pick this file, Model card and upload, Test LoRAs, Average and Score folders;
    a soup that mixes configurations goes in the race's own files, not in a column, and blind votes are kept per
    configuration.
- **4.100.0:** Compare also has **Settings that differ** (a table of the settings that differ between the runs).
  - **Experiment** statistics for seed repeats (per arm: runs, mean, spread, 95% interval, a chart, the difference to
    the baseline arm and how many runs would settle a gap; the choices are shared with the classic page).
  - **Average** (a seed soup made now on the CPU, a probe-selected soup run started from Compare after a confirm, and
    post-hoc EMA of a run's step saves; a new file never replaces an existing one, it gets `-2`, `-3`, and the classic
    Average now and EMA buttons now do the same).
  - **Score folders** (score the pictures of runs and of typed folders on this PC against the references; folders are
    only read, results go to `output/_compare`, and while it runs on a GPU no training, queue or LoRA test starts on
    it).
  - **Pick this file** gains **Model card** and **Upload to Hugging Face**: the upload first shows a plan (repo,
    visibility, files and sizes) and sends nothing until you confirm; a token typed there is used for that upload only
    and never saved.

</details>

<details><summary>Changes 4.75.0 to 4.99.0</summary>

- **4.99.0:** Compare has **Test LoRAs**: a side panel that renders the same prompts and seeds with each run's file
  (the one at the slider step; more files, soups and files from a Fleet instance can be added) at several strengths
  (default 0.8, 1.0, 1.2), on this PC or on a Fleet instance, and scores them.
  - With the defaults it is two clicks to Start.
  - The results open on Compare: a grid of prompt and seed by file and strength, a scores table with the best strength
    and the winner, Export (grid picture, spreadsheet, PDF), Blind compare of two columns, and **Pick this file**,
    which opens that run's exact file with the strength noted (a file on an instance is first downloaded to this PC).
  - Tests started on the classic Test LoRAs tab show up here too.
- **4.98.0:** Compare also has **Blind compare**: choose side X and side Y (each a run and a step; one run at two
  steps works too) and vote on their probe pictures pair by pair with the names hidden and the sides shuffled: **X
  better** (1), **Y better** (2), **Same** (3), **Both bad** (4, a loss for both), **Skip** or **Stop**.
  - The names show after each vote; a vote cast after **Show names** is kept but not counted. **Your votes** under the
    pictures lists wins, losses, ties and both-bad per run and step, and how often the automatic scores agreed with
    you; it shares its votes with the classic page's Blind compare.
  - A votes file that cannot be read is now kept aside as `_votes.unreadable-<time>.json` in the Previous Runs folder
    instead of being replaced.
- **4.97.0:** **Compare** works: tick two to twelve runs on Runs and press Compare (or **Add run** on the page).
  - Each run keeps its own colour and line style; one step slider moves all of them; the likeness, loss, identity and
    region charts lay the runs over each other (**On one scale** rescores the likeness probes on one face / body
    scale, as the classic switch does), each with a **Table** of its values; below, one column of probe pictures per
    run at that step (a run with no picture there shows its newest earlier one, marked).
  - **Pick this file** on a run lists its saved files with the one at that step chosen (or the nearest earlier one),
    with **Download** and **Copy to ComfyUI**. Runs 7-12 get a second row of charts. Race runs come to Compare in a
    later release.
- **4.96.0:** **Continue** (Runs, and a run's ... menu) also works for a run trained on this PC whose folder still
  holds a saved training state (`save_state` on): Train gets that run's settings, resuming from its newest complete
  state, with its job name and output folder; Undo puts the page back and nothing starts.
  - The note says the step it carries on from, that the final LoRA and the checkpoints of the steps it reaches again
    are replaced (older logs are kept as segment files), and when Steps must be raised because the run already reached
    them.
  - Fine-tunes and races keep no training states, so they get no Continue.
- **4.95.0:** **Run as** (at the end of Experiment and of Guided) can be **Several seeds**: type `1-4`, `1, 3, 7` or
  `+1` and the same settings run once per seed as `<job>_s<seed>`, grouped as one experiment on Previous Runs.
  - **Start 3 runs** starts the first and queues the others at the front of the queue (every seed is checked first:
    one refusal and nothing is started or queued); **Queue 3 runs** adds them all. A race or resuming a training state
    cannot run as several seeds.
  - Saving the config also writes `<name>.runset.json` beside it, so Load brings the seeds back (the classic page
    ignores that file).
  - The summary also shows three rough **Estimates**: whether the run fits this PC's GPU (from your own measured runs;
    the model-size table alone never says it fits), how long it takes (a range from your earlier runs with the same
    model, GPU and settings) and how much disk it needs against the free space.
  - Each says what it is based on, and says unknown when no earlier run is like this one.
- **4.94.0:** Train also has a **Guided** view (the switch at the top: Guided / All settings), the new UI's version of
  the setup Wizard and run by the same code: pick what you train (character, style or object) and, for a character,
  what the likeness covers; the app sets the recommended values and lists every other recommendation with its reason
  and a **Use** button (**Apply recommended** takes them all as one Undo).
  - A value you set yourself is never changed unless you ask. The experimental extras each show how well they were
    tested (a badge) and a **What is this?** panel.
  - **Recipes** start you from a saved set of settings: the three built-in ones (the goals) and your own (**Save as
    recipe** in the config menu; one file each in the Trainer's settings folder, without your folders, files,
    datasets, trigger word or any token). Prompts that name your trigger word keep `{trigger}` in its place, so they
    name the next run's subject.
  - **Check probe noise** beside Start runs the probe noise check of the listed LoRA files. **Try the new UI** now
    opens the new UI's start page.
- **4.84.0:** **Train** works too, with every setting (All settings): eight sections with their sub-groups, the same
  show/hide and greyed-out rules as the classic Train tab, a summary of what will run with its problems, Start and Add
  to queue, the config menu (load, upload, save, download, Undo, reset, and moving the settings to and from the
  classic page), the dataset rows, the configuration race editor, and the model link with its Check button and the
  Civitai token box.
  - On the Runs page, Run again opens a run's settings on Train under a new name. The settings you edit are kept on
    the Trainer itself, so a second tab or your phone sees the same ones.
- **4.75.0:** **Runs** works: one list of every run on this PC and in Previous Runs, grouped by state, with the queue;
  and a page per run with its numbers, loss and likeness charts, newest pictures, every picture by step, the training
  maps, the log and the saved files, plus Stop and save (named Stop before 4.133.0), Kill, Drop and Continue from for
  a race, rename, remove and Keep newest N.
  - A Settings page (gear menu) holds notifications, what happens when the queue ends, the Previous Runs save folder
    and the ComfyUI LoRA folder. It works on a phone too.

</details>

New to LoRA training? Start with **Guided** on the **Train** page. In the classic UI (`/classic`) the same help is the
**Wizard** tab: it sets up a character / person LoRA (or, since 4.19.0, a style or an object) in seven short pages:

1. **Start:** what you are training (character / person, style or object), the job name, the trigger word, and for a
   character what the likeness should cover.
2. **Model:** the base model.
3. **Photos:** the datasets, a check of your photos and their captions. The photos also become the likeness
   references.
4. **Training:** steps, learning rate and LoRA rank.
5. **Samples & probes:** sample prompts, how often to draw previews, save a checkpoint and run a likeness check.
6. **Extras:** *Do you want to use any experimental settings?* No (recommended) keeps the setup as it is and
   switches every extra off; Yes lists them by group.
7. **Review & start:** review any problems found, save the config, add it to the queue, or start training.

<details><summary>More about the wizard's pages</summary>

- **Start, what the likeness covers:** face focus (the recommended one); face and body; face only; *Advanced* adds
  body focus and body only.
- **Model:** it lists the ones meant for training; *Advanced* adds the rest, a custom model and the model files.
- **Extras, the groups:** adapter and optimizer, likeness boosters, noise levels, the configuration race.
- **Extras, how well tested:** each shows it (*Tested by others*, *Small or mixed result*, *Only speed tested*, *Not
  tested yet*) and has a *What is this?* button: what it does, what testing found so far with the numbers, and its
  cost and limits.
- **Filled in for you:** the identity recipe (see
  [Identity training](#identity-training-what-each-step-teaches-character-loras)) with LoRA rank 32 / alpha 32,
  adamw8bit at 1e-4, and recommendations worked out from your GPUs (memory) and your photos (count and size) for the
  hardware, resolution, steps and samples.
- ***Reset*** puts that setup back.
- **Advanced**, at the top of the wizard, shows every setting on every page, each with its recommendation (*Use* takes
  one, *Apply recommended* every one on the page).
- The same switch on the **Train** tab shows that tab's *Advanced options* panels, experimental settings and tool
  sections (LoRA Isolation, Configuration race, Seed soup, Post-hoc EMA, Probe noise check). With it off the Train tab
  keeps to the everyday settings, though an experimental setting that is switched on stays in view.
- The wizard edits the same settings as the Train tab, which is also where styles and concepts are set up.
- *Start training*, *Stop* and *Kill* sit in the bar at the bottom of the Train and Monitor tabs.

</details>

**Style and object goals (since 4.19.0).** *Style* is for an art or photo style that applies to anything, *Object* for an
animal, product or thing. Neither uses the identity recipe or likeness probes.

**There is no automatic likeness score** for them, so you pick the best checkpoint by eye: from the samples, on the
**Test LoRAs** tab, or with **Blind compare** on **Previous Runs**.

<details><summary>What the wizard sets for a style or an object</summary>

- **Off or empty:** the wizard leaves the face and body references and probe prompts empty, sets `probe_every` 0 and
  keeps the probe-dependent options off (probe checks, best checkpoint thresholds, the race, block audit, resolution
  step-up).
- **Kind:** it marks each picked dataset's Kind as `style` or `thing`.
- **Samples:** it still turns on sample pictures at every checkpoint, so you have something to judge by.
- **A style** starts at rank 32 with the style-friendly `logsnr` timestep sampler and mirrored copies on.
- **An object** starts from the generic concept values (rank 16, 1e-4) with mirrored copies on, which you should turn
  off if the object is not symmetric (text, a logo). The object values are starting values, not measured.
- The Qwen-Image 2.1 and Klein recipes are the models' own.
- **No automatic look score:** a planned one did not pass its measurement. The Samples page then has no likeness-check
  controls, and the Extras page leaves out the likeness boosters and the configuration race.

</details>

<details><summary>A style trains on CAME at 5e-5 (since 4.61.0)</summary>

- **Which models:** a style trains on **CAME at a fixed 5e-5** on MOSS-Image, Anima, Qwen-Image 2.1, FLUX 3 Klein,
  Krea 2, Z-Image Turbo, SDXL, MiniMax H3 Image and MiniMax H3, after Fizgig's Style presets.
- **Fizgig's test:** on an 8-picture papercut set, Muon at 5e-5 learned no style on MOSS-Image in 50 epochs while CAME
  had it by epoch 20; on H3 Image and H3 CAME brought people into the style where Automagic v3 left them nearly
  photographic.
- **The exception:** Z-Image Base keeps Muon at 1.5e-4, where CAME learned no style.
- **Not compared:** Fizgig compared CAME with Muon and Automagic v3, not with AdamW8bit (the wizard's earlier style
  pick), and **CAME has not run on a real model in RulZ AI Trainer yet**; other models keep their earlier style picks.

</details>

<details><summary>Style and object values from the training community (since 4.146.0)</summary>

- Since 4.146.0 the style and object values also follow what the training community reported in its Discord channels
  (banodoco, AI Toolkit and OneTrainer, to 12 December 2026): runs people trained and showed results for, not guesses.
- None of it is measured in RulZ AI Trainer, and every reason says where it comes from.

**Style steps per model.** The usual 100 epochs is kept inside a range where the community kept its style checkpoints:

| Model | Steps | What the community saw |
|---|---|---|
| Krea 2 | 1000-1500 | an anime style was the keeper at 1500 and over-cooked at 3500 |
| MOSS-Image | 1000-2000 | a 650-picture set was almost burnt by 1500 |
| FIBO 2 | 400-800 | converged at 300-500 |
| Ideogram 4 | 1000-3000 |  |
| Z-Image Turbo | 1000-2500 | one style good at 2250, ruined by 2750 |
| Z-Image Base | 2000-6000 | it converges slowly |
| LTX-2.3 and LTX-2.5 | 4000-10000 | a style picks up at 2000-5000 steps, the whole of it took 10000-20000 on a 600-clip set |
| Other models | 1000-4000 | the usual range |

**Rates and ranks**

- Ideogram 4 starts a style and an object at **5e-5** (was 8e-5 for a style, 1e-4 for an object): 1e-4 burnt
  characters and 2e-4 destroyed a model by step 1500.
- A Z-Image Base style trains at **rank 64** (a style stalled at about 70-75% of the look at rank 32 and below, and
  reached about 95% at 64).
- An LTX-2.3 style also trains at **rank 64** (it fixed rank 32's washed-out colours).

**Notes**

- MOSS-Image SFT as the training model gets "train on Base": style LoRAs trained on SFT turned to a mess by about 500
  steps, while Base-trained ones work on SFT too. A MiniMax H3 style is told that pictures alone kill the motion.
- An object on Krea 2, FLUX 3 Klein, FLUX.2 Klein, Z-Image, Ideogram 4 and LTX gets what the community found for
  objects there (often that objects were hard: no trained object recipe was posted for any model).

</details>

**MOSS-Image defaults (since 3.54.0).** For a character on MOSS-Image the wizard also sets a few values of its own.
They come from MOSS users' posts in the community Discord logs and were not compared against the old values in RulZ AI
Trainer.

<details><summary>The MOSS-Image values</summary>

| Setting | Value | Why |
|---|---|---|
| `timestep_sampling` | `reference` | MOSS's own high-noise curve, median sigma about 0.75; `timestep_shift` 1, resolution shift off |
| `weight_decay` | 1e-4 | the trainer's default is 0.01; MOSS users ran 5e-5 to 2e-4 |
| Training sizes | 0.25 + 0.5 + 1.0 MP | 512, 768 and 1024 px buckets, on a card with 12 GB or more; sizes above your photos' are left out |
| `sample_skip_layer` | -1 (off) | the trainer trains block 22, and skipping it while sampling strips that likeness |
| Previews without the turbo LoRA | 25 steps at CFG 3.5 |  |
| Rank, optimizer, rate | 32, adamw8bit, 1e-4 | unchanged |

- These land when the wizard sets up, and again if you pick MOSS-Image on the Model page afterwards (the identity
  preset applies only once, when switched on, so it does not overwrite them); switching to another model takes them
  back. The Train tab's *Weight decay* and *Skip layer* fields show them.
- Switching the identity preset on from the Train tab still sets `logit_normal`.

</details>

**Race.** *Configuration race* among the wizard's extras trains several configurations against each other. The start
button then reads *Start the race*.

<details><summary>What the race's page asks for</summary>

- **The racers:** how many (2-8), which settings may differ, one card per racer with a field for each, filled in with
  the base value; only what you change is written into that racer's row.
- **The rules:** whether the lowest racer leaves after each round and after how many warm-up rounds, whether a racer
  leaves when it stops improving, the relay.
- **The cost:** the race's cost in training steps.
- The Train tab's Configuration race section holds the same rows.

</details>

**Dark or light.** The WebUI has a dark look (the default) and a light one. The first time you open it in a browser it
asks which one you want (*Choose a look*); the sun / moon button beside Help switches between them at any time. The
choice is kept per browser (its local storage).

**The usual path on the Train tab**

1. **Dataset**: a folder of images. Each image may have a same-name `.txt` caption. Use *Scan dataset*
   to see the aspect-ratio buckets. Pick one or more *Training resolutions* (megapixels); see
   "Training resolutions and resolution step-up" below.
2. **Model**: choose one of the base models in the list (or a custom local directory / HF repo id).
   - *Download now* fetches its single files ahead of the first run (into Hugging Face's cache): about 10 to 20 GB for
     most, about 32 GB for P-H3-Image, about 50 GB for MiniMax-H3-Image and over 50 GB for MiniMax H3.
   - With a diffusers folder (`model_source: hf`) the button is *Download / verify model* and the folder goes into
     `models/`.
   - PAN 2 has no single files to download: make them once with `scripts/pan2/convert_pan2.py` (see [PAN 2](#pan-2)).
3. **Start training**. The run's page under **Runs** (the *Monitor* tab in the classic UI) shows progress, loss curve,
   log and sample images.
4. Results: `output/<job>/<job>_<step>.safetensors` (checkpoints) and `output/<job>/<job>.safetensors` (final).

<details><summary>What is checked before the start</summary>

Before a run starts, the Train tab lists the usual mistakes, with *Start anyway* (never a block). The wizard's review
lists the same:

- images with no caption;
- captions that already hold the trigger word (it is put at the start of every caption, so they would have it twice);
- a learning rate well outside the usual range: a third of the lowest to three times the highest of the recipes (LoRA
  5e-5 to 2e-4, full fine-tune 1e-5). Self-tuning optimizers are not checked, and neither are the wizard's own lower
  or higher rates for a few models.

</details>

<details><summary>Training goes on without the page</summary>

- Training runs as its own process: reloading or closing the page, opening it from another browser, or restarting the
  WebUI does not stop it, and the page reconnects to the running job (it opens on *Monitor* and loads the job's
  settings into the form). *Stop* (saves the LoRA) and *Kill* work on a reconnected job too.
- Switching to another tab and back does not reload the page: it stays as you left it for up to an hour away, then
  catches up. (Of the classic pages that were left or closed, only the last three are kept.)

</details>

**Save now and Sample now** sit beside *Stop* (on a run's page in the new UI, in the bar at the bottom of the classic
one, and on a vast.ai run). They save the LoRA, or render your sample prompts, once after the current step, and the run
goes on.

<details><summary>What Save now and Sample now do</summary>

- They do what a scheduled save or sample round does: the same file names, the averaged weights with `lora_ema`, the
  likeness scores of the samples, and a save counts for *Checkpoints to keep* (`keep_checkpoints`).
- A save writes a training state too when each LoRA save does (`save_state` on and `save_state_every` at 0, the
  defaults), so a run can be resumed from that step. It counts for `keep_states`: at 1 it replaces the state before it.
- The training itself stays the same: the run draws the same pictures and the same noise as without them.
- Pressed for a step that saves or samples anyway, nothing is done twice. After the last step, or after *Stop*, the
  final save and the final samples follow by themselves. A race side by side on several GPUs that you stop before it is
  decided is the exception: it saves each configuration that was training, and renders no samples.
- A run stopped at a step whose samples are all there does not render them again at the end: the weights are the same.
  (A full fine-tune does, because its last window goes back into the model first.)
- *Sample now* needs sample prompts; without them it is off, or says so. Both work only while the run trains its steps:
  not while it loads or caches, not while a relay race waits for your pick, and not in the likeness reward stage.
- A full fine-tune saves at the end of its cycle, when every window has trained alike.
- A race saves and samples the configuration that trains now. A race side by side on several GPUs does it for each one
  that trains at that moment.
- A save or a render that fails is logged and the run goes on.
- The buttons leave a file in the job folder (`SAVE_NOW`, `SAMPLE_NOW`) that the trainer removes as it takes it. An
  instance on vast.ai needs a RulZ AI Trainer that knows them.
- For a run on vast.ai the page shows the instance's own answer, which says when it is done. *No answer came back: it
  may have arrived* means that the connection was lost after the request went out. Look for the new file before you
  press again, or it may be done twice.

They were tested with small runs on a CPU, not yet on a GPU or on a rented instance.

</details>

**Training queue.** *Add to queue* (next to *Start training*, and on the wizard's last page) saves the current
settings as a run that starts by itself when the one running now, and every run queued before it, is done. The WebUI
is what starts the next run, so keep it running.

<details><summary>How the queue works</summary>

- "Done" means finished, stopped or failed. With nothing running, a queued run starts right away.
- The *Queue* section on the Monitor lists the waiting runs (move them up or down, remove them), pauses or resumes the
  queue, clears it and shows the last runs it started (or why one could not start: that run stays first and the queue
  pauses).
- Each queued run is a full copy of the settings at the time you added it, so you can change the form for the next one
  straight away.
- A job name that is running or already queued gets the next free name, since the later run would write over the
  earlier one's folder (it was refused before 4.140.0; see **One name, one run** below).
- *Kill* pauses the queue; *Stop* goes on to the next run.
- The queue is kept in `output/_queue.json`. A WebUI restarted with runs waiting and nothing running pauses the queue
  until you *Resume* it.
- If that file is damaged, the queue starts a new one and a notice says so. The runs that waited are kept in
  `_queue.unreadable-<time>.json` beside it: add them again, then move or delete that file and the notice goes.
- While another program holds the file, the notice says that the queue cannot be read, and no waiting run starts.

</details>

## Notifications and after-queue actions

New in 4.15.0. Open **Settings** (the gear) and its *Notifications* card; in the classic UI, the *Notifications* button
in the Monitor's *Queue* section. Add a channel (ntfy, a Discord webhook or a generic JSON webhook), paste its URL and
pick what it should tell you. Send a test message to check the channel.

**The URLs are secrets.** The channels are saved in `.rulz_settings.json` in the app folder (kept out of git), so do
not share that file.

<details><summary>What a channel can tell you, and what is sent</summary>

- **On this PC:** a run finished, failed, was stopped or is getting slower, an automatic LoRA test finished or failed,
  the queue ran empty, or the queue paused because a run could not start.
- **On a rented instance:** it could not stop itself after its runs, so it goes on billing.
- A new channel has the last two ticked. A channel you saved before they existed keeps its own list: tick them there.
- **On vast.ai:** a run finished, failed, was lost or was continued after an interruption, a run could not be started,
  an instance went down, a watch you set went off, a send needs you.
- **Spend:** your daily budget was passed, or the credit is running low.
- Job names, steps and instance numbers are sent, to the service you choose; no folder paths and no settings, and
  pictures only when you tick them (below).
- Nothing is sent until you add a channel.
- Vast.ai events are also sent while only `scripts/vast/rulz_fleet.py daemon` is running.
- A run the out-of-memory recovery started again is not reported as failed, and events from before you added the first
  channel are not sent late.

</details>

**Pictures and a link.** Each channel has two boxes, *Send pictures* and *Link to the run*, both off. They add to the
finished, failed and stopped messages of runs on this PC and of vast.ai runs. **A picture of a face leaves your PC**, and
anyone who knows a public ntfy topic can read it.

<details><summary>Which picture is sent, where the link goes, and who can see them</summary>

- Other messages stay text. A stopped vast.ai run is told as finished.
- The picture is the best probe render of the run (the winner's in a race), else the newest sample picture of the run
  that ended (an earlier run's samples in the same job folder are not sent). In an image-edit run a sample of a prompt
  comes before an edit sample; without sample prompts it is an edit of one of your training pictures that is sent.
- It is a small JPEG copy (at most 1024 pixels on its longest side and 1 MB) with its metadata removed; the original is
  never sent.
- A run with no still picture gives the text alone. So does a picture the service refuses or that cannot be uploaded,
  and the dialog then shows why under *Last problem*.
- The link opens the run's **Pictures** page in the new UI over Tailscale, so start the WebUI with `--tailscale`
  (`run_webui_tailscale.bat`). Without it the message has no link. Tap the notification (ntfy) or the link (Discord,
  webhook).
- ntfy.sh keeps the file for a few hours and Discord keeps it. A generic webhook gets the picture inside its JSON
  (`picture`: `filename`, `mime`, `base64`; `link`). The link holds the names of your PC and of your tailnet.
- A vast.ai picture comes from the files downloaded so far (every 5 minutes, and after the run ends), so it can be a
  little old, and there is none when probe and sample downloads are off.
- The old *Send pictures* box did nothing. A tick you made there is not carried over: tick the new box.

</details>

**Launcher notifications.** When a run ends, the app also leaves a small job note that the RulZ AI Tools Suite
launcher shows as a Windows notification and in its news list. It needs the launcher and no channel.

<details><summary>Which runs leave a note</summary>

- A run that is done or failed, here or on a vast.ai instance the Fleet follows; not one you stopped, not one under a
  minute.
- The note has no error text and no path.
- A vast.ai run that was lost is told at once as failed, also when the Fleet then carries it on; the carried-on run
  tells its own end.

</details>

**When the queue is empty** (same section) can put this PC to sleep, hibernate it, shut it down or run a command you
type. It works once, after a 60 s countdown you can cancel.

<details><summary>The countdown, and when nothing happens</summary>

- When the queue next runs empty, a 60 s countdown starts (a banner on the Monitor, with *Cancel*, and a message to
  channels that want "the queue is empty").
- Then the action runs and the setting goes back to *Do nothing*, as it does when you cancel.
- Nothing happens, and you are told why, if a run, a LoRA test, a vast.ai run or send, or rendering on this PC is
  still going when the countdown ends.
- A download from vast.ai is different: the countdown waits for it, the action stays chosen, and a full countdown
  starts when the download has finished.
- An automatic LoRA test is waited for too: the queue does not count as empty until it is over.
- It is not offered on a vast.ai instance, which has its own stop switch.

</details>

**Keep this PC awake while it works** (Windows only; on by default; the *Queue* section, and *Settings* > *This PC* in
the new UI) stops Windows from going to sleep by itself while this PC has work.

<details><summary>What counts as work, and what does not</summary>

- **Counts:** a training run, waiting runs in a queue that is not paused, a LoRA test or scoring, a vast.ai run (active,
  or waiting in a Fleet queue that is not paused), a send or a download, and the after-queue countdown.
- *Render on this PC* counts for as long as it is switched on, also between its rounds, so turn it off when you are
  done with it.
- The screen can still turn off, and the sleep button and the lid work as before. When the work ends, and just before
  the after-queue action, the PC may sleep again.
- A training run also keeps the PC awake by itself, so a run that goes on after the WebUI is closed is covered;
  switching the setting off does not change a run that is already going.
- Fleet work done only from the command line, without the WebUI, is not covered.
- A vast.ai run or send that stays listed as going keeps the PC awake until it ends or you switch this off.
- Not yet tried on a real Windows PC.

</details>

**Test the LoRAs when a run ends** (off by default; the *Queue* section, and *Settings* > *This PC* in the new UI) tests
every finished run of this PC by itself, before the next queued run starts. See
[Automatic test when a run ends](#automatic-test-when-a-run-ends).

**A warning when a GPU is already in use** (on by default, from 2.5 GB; the *Queue* section, and *Settings* > *This PC*
in the new UI) tells you when other programs, such as ComfyUI or a game, already hold that much of a GPU the run uses.
It is a warning only and the run still starts; 0 turns it off.

<details><summary>Where it shows, and what it leaves out</summary>

- It names the GPU and how much of its memory is taken: in the new UI's summary, on the wizard's last step, in the
  classic *Before you start* dialog, and in the start message and `train.log` of a run started directly or by the
  queue. The app cannot name the program.
- A send to vast.ai never shows it, and an out-of-memory restart does not repeat it.
- A GPU the app is using itself (a run, a LoRA test, scoring, *Render on this PC*) is left out, also for half a minute
  after that ends: a queued run that starts right after another is therefore not checked on the GPUs the first one used.
- A heavy desktop or browser can pass 2.5 GB by itself: raise the number then.
- The summary reads the GPUs again only when a setting or the run state changes, so it can lag behind after you close a
  program.
- It needs `nvidia-smi`. Not yet tried on a real GPU.

</details>

<details><summary>Why these settings show only on the PC itself</summary>

- The notification settings, the after-queue action and the two settings above are shown only on a page opened on the PC the WebUI runs on
  (not over Tailscale or the network): the command runs on this PC, and a test message can reach any address this PC
  can.
- A saved URL is never sent back to the page: the dialog shows it masked, and you type a new one to replace it.

</details>

**One name, one run.** A new run never goes into a folder that already holds an earlier run's files. Since 4.140.0
*Start training* and *Add to queue* give a taken name the next free one: `my_lora_001`, `my_lora_002`, ... (they
refused it from 3.20.0).

<details><summary>How the new name is picked and shown</summary>

- A name that already ends in a number counts on from it with as many digits as it has: `my_lora_007` becomes
  `my_lora_008`, `my_lora_2` becomes `my_lora_3`.
- The message after the click says so ("Started job 'my_lora_001' ... It is named 'my_lora_001' because 'my_lora'
  already has an earlier run's files."), and before the click the review lists it as a warning ("This run will be
  named 'my_lora_001' ...").
- The job name on the page stays as you typed it, so the run after that is `my_lora_002`; type another name whenever
  you want one of your own.
- *Add to queue* does the same for a name that a running or waiting run uses, *Start* for a name that waits in the
  queue (the waiting run keeps the name and its folder), and so do *Run again* and *Queue again*.
- A run that already waits in the queue is never renamed when its turn comes: if its folder was filled since (by hand,
  or by a start outside this WebUI), it is refused then, with the free name.
- On Windows, names that differ only in upper and lower case are one folder and count as one name.
- After Fizgig's "one name, one run" (November 2026).

</details>

<details><summary>What makes a folder taken, and which runs keep their name</summary>

- **Why:** two runs in one folder would mix their checkpoints, training states, samples and probe records, and the
  later one would write over files of the same step.
- **Taken:** a LoRA file (`.safetensors`), a `state_XXXXXX` folder, or a picture or clip under `samples`, `probes` or
  `training_maps` from after step 0.
- **Free:** a folder whose run saved none of these is free: a run that failed while loading, or one you stopped in its
  first minutes to fix a setting (it has its settings, logs, and the step-0 sample and probe a run makes before it
  trains).
- **Keeps its name:** carrying the same run on is not a new run. *Resume from training state* with a state folder of
  that job (or a file in it), and out-of-memory recovery's restarts, start as before and keep their name (such a run
  cannot wait in the queue beside itself: that is still refused).
- **Numbered like any other:** a run that starts from a LoRA file (*Resume from*) or from another job's training
  state, a fine-tune's *Continue from deltas*, a probe-picked seed soup and a probe noise check. Each would replace
  the earlier run's settings and logs in that folder.

</details>

On vast.ai the same holds (4.140.0): **Send to vast.ai** and the Fleet queue number a taken name too.

<details><summary>Names on vast.ai in detail</summary>

- **When a send is numbered:** when its name waits in the Fleet queue or runs from an earlier send, and, at the
  instance's own check before anything is queued, when the name is taken on that instance (a run of that name runs or
  waits there, or its folder there holds an earlier run's files).
- The send's card and its *The instance checks the run* step name the new name.
- **One refusal stays:** while a send of that name is still on its way (it rents, boots or uploads and has not queued
  its run), a second send of the name is refused ("A run called my_lora is already being sent: wait until its run is
  queued ..."), so that a click made twice, or a second try while the first still waits for vast.ai, never rents a
  second instance.
- **The Fleet queue:** adding to the Fleet queue (the Fleet tab's *Add*, *Queue again*) does the same when the run can
  go to one instance only.
- **Left as before:** a run that several instances could take (another instance may have the name free; the run is set
  aside only when every one of them refuses it), a part of a split race, a run that carries on from a training state,
  and `--overwrite`, which still moves the earlier run's folder aside.
- The instance's own `start --job` command still refuses a taken name and names the free one: it is this PC that picks
  the new name, so the run is looked for under the name it really has.

</details>

**The classic Train tab** shows one section at a time: pick it in the list on the left (a *Section* dropdown on a
narrow screen). Each setting's explanation sits beside it; click a long one to read all of it.

***Save* / *Load*** (in the Train tab's *Job* section) store the whole form as YAML (Browse opens in `configs/`).
*Download* and *Upload*, beside them, do the same with a file on the device your browser runs on.

<details><summary>Older config files, and what is kept for you</summary>

- Loading a config saved by an older version fills every option added since with its default, appends those options to
  the end of the file (your values and comments are left as they are) and lists them under the buttons.
- Options a newer version no longer has are ignored instead of refusing the file.
- `configs/example.yaml` ships with the repo and is never modified.
- *Download* and *Upload* are the ones to use when the WebUI runs on another computer.
- Every setting and the *Advanced* switch are kept as you change them (`.webui_form.json`), so a reload or a restarted
  WebUI comes back as you left it; *Reset* puts the defaults back.

</details>

### Remote access with Tailscale

To use the WebUI from your other devices (laptop, phone), start it with Tailscale:

- **Windows:** double-click `run_webui_tailscale.bat` or run `run_webui.bat 7870 tailscale`.
- **Linux:** run `./run_webui.sh 7870 127.0.0.1 tailscale`.
- **Anywhere:** `python webui.py --tailscale` and `RULZ_TAILSCALE=1` do the same.
- **RulZ AI Tools Suite launcher** (1.13.0 or newer): turn on *Tailscale remote access* on RulZ AI Trainer's page and
  press *Launch*.

**Requirements:** Tailscale installed and logged in on this machine, and HTTPS certificates turned on for the tailnet
(admin console > DNS > HTTPS Certificates).

It runs `tailscale serve`, so the WebUI stays bound to `127.0.0.1`. Tailscale publishes it over HTTPS at
`https://<machine>.<tailnet>.ts.net:7870`, and only devices logged in to your tailnet can open it.

<details><summary>The address, stopping, and file dialogs</summary>

- The URL is printed on start (in the log), and the tray icon's menu has **Open Tailscale address**.
- It uses its own HTTPS port, so an existing `tailscale serve` on the default port (ComfyUI, for example) is not
  touched.
- When the WebUI stops (**Quit** in the tray menu, Ctrl+C, closing its console window, logging off), the address
  switches to a short "RulZ AI Trainer is not running" notice instead of a 502 error, and the next start brings the
  WebUI back on it.
- Only a hard kill (Task Manager, a crash) leaves the 502; so does a Quit whose WebUI did not stop within 25 seconds,
  because the tray then ends it the hard way.
- `tailscale serve --https=7870 off` removes the address for good.
- Browsers that connect remotely get no native *Browse* dialogs, because those would open on this machine's screen:
  *Browse* opens a browser of this machine's files inside the page instead, and datasets can be uploaded on the
  Dataset tab.

</details>

### CLI

```bash
python -m rulztrainer.train --config configs/example.yaml --set steps=1000 --set job_name=cat_lora
```

A config file can be saved in any encoding an editor uses (since 4.156.0).

<details><summary>Which encodings</summary>

- UTF-8 with or without a byte-order mark, UTF-16 (Notepad's "Unicode", PowerShell's `>` and `Set-Content`) or the
  Windows ANSI code page, as Fizgig reads its prompt files.
- Before, the last two stopped with a `UnicodeDecodeError` when the file held a letter outside ASCII (`café`).
- When a newer version adds the missing options to an older file, the file keeps its own encoding.

</details>

`python -m rulztrainer.checkrun` queues short runs of the features that have not run on a real model yet and reports
which passed: see [Check run](#check-run-the-untested-features-on-a-real-model-rulztrainercheckrun).

## Running on vast.ai

Everything needed is in `scripts/vast/` and the repo is public, so a template only has to point at it.

**Create the template** (once), either with the CLI:

```bash
pip install vastai && vastai set api-key <your key>
bash scripts/vast/create_template.sh
```

or in the web editor (Templates -> Create) with these settings:

| field | value |
|---|---|
| Image path:tag | `vastai/pytorch:cuda-12.8.1-auto` (CUDA 12.8 build: RTX 30 / 40 / 50 series hosts) |
| Launch mode | Jupyter + SSH, direct connections |
| On-start script | `/opt/instance-tools/bin/entrypoint.sh` |
| Ports | `1111`, `7870`, `8080`, `22` |
| Environment variables | `PROVISIONING_SCRIPT=https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/app/rulz-trainer/scripts/vast/provision.sh`<br>`PORTAL_CONFIG=localhost:1111:11111:/:Instance Portal\|localhost:7870:17870:/:RulzTrainer\|localhost:8080:18080:/:Jupyter\|localhost:8080:8080:/terminals/1:Jupyter Terminal`<br>`OPEN_BUTTON_PORT=1111` |
| Disk space | 120 GB (a base model download is about 10 to 20 GB, over 50 GB for MiniMax H3; datasets, caches and outputs come on top) |

**Your token.** Put `HF_TOKEN` (needed for gated repos, such as BFL's FLUX 3 Klein and FLUX.2 Klein 9B files; FLUX.2
Klein 4B is not gated) into your **account** environment variables (cloud.vast.ai -> Account -> Environment
Variables), never into the template.

Account variables are injected into every instance and land in `/etc/environment`, where the WebUI and the training
subprocess read them.

**Rent an instance** from the template (one 16 GB+ GPU is enough; two GPUs enable the multi-GPU modes). Then click
*Open* on the instance: the Instance Portal lists **RulZ AI Trainer** (the WebUI), Jupyter (file browser + terminal
for uploads and downloads) and the tunnel links.

<details><summary>What the first boot does, and how long it takes</summary>

- **The code:** `provision.sh` fetches the trainer's branch of the repo into `/workspace/RulzTrainer` (about 14 MB;
  the suite's other apps and branches are not downloaded).
- **The requirements** go into the image's `/venv/main` (its torch is reused; with `uv`, which the image ships, and
  with pip for whatever uv cannot install; `RULZ_NO_UV=1` uses pip alone).
- **The WebUI** is registered as a supervisor service.
- **Time:** on a host that already has the image this is usually done a minute or two after the instance starts
  running.
- A host that first has to download the image (12 GB) needs several minutes more: vast.ai shows the instance as
  *loading* for that time, and nothing of RulZ AI Trainer runs yet.
- **The log:** the Instance Portal's log viewer (`/var/log/portal/provisioning.log`) shows the install and how long
  each step took. The image runs a failed install again (three tries, then once on every restart of the instance).
- **Access:** the WebUI is proxied by Caddy on port 7870 with the portal's token / basic auth, so it is never open to
  the internet unauthenticated.

</details>

**Datasets.** On the WebUI's Dataset tab, *Create dataset*, open it and upload images and `.txt` captions from your
own computer or phone (drag and drop, or click to pick), or put them into `/workspace/RulzTrainer/datasets/<name>`
with Jupyter / `scp` / Syncthing.

**Results** are written to `/workspace/RulzTrainer/output/<job>/`. **Download them from Jupyter before destroying the
instance** (the disk is gone with it; stopping keeps it).

<details><summary>Uploads, model files and the file browser</summary>

- **Uploads** go one file at a time in 8 MB pieces, so a dropped connection (a phone's screen turning off, a network
  switch) costs one piece, which is sent again after a pause, and the files already sent stay.
- The uploader shows each file and the megabytes sent, keeps a phone's screen on while it works (where the browser
  allows it, over https) and asks before you leave the page mid-upload.
- **Model files:** downloaded model files stay on the instance disk between runs (single files in Hugging Face's
  cache, a diffusers folder in `models/`).
- **Browse:** every path field's Browse button opens a browser of the instance's own disk inside the page (folders,
  and files of the field's type with their sizes; shortcuts to RulZ AI Trainer's `models` / `datasets` / `output`,
  `/workspace`, home and a ComfyUI `models` folder when there is one), so single model files, the dataset and the
  config are picked instead of typed.
- The same browser opens for any viewer that is not at the machine's own desktop; there the system dialog opens.

</details>

**Auto-download your own model files from a Hugging Face Storage Bucket.** Add
`RULZ_MODEL_BUCKET=speedyrulz/MOSS-Image-bucket` to the template's environment variables (web editor: Environment
Variables; CLI: `MODEL_BUCKET=speedyrulz/MOSS-Image-bucket bash scripts/vast/create_template.sh`).

<details><summary>How the bucket download works, and which field gets which file</summary>

- After the install, `provision.sh` syncs the bucket into `/workspace/RulzTrainer/models/bucket/` in the background,
  keeping its folder layout, so the WebUI is usable (dataset uploads) while about 18 GB come down.
- Progress is in `models/bucket_download.log`; `models/bucket/.download_complete` appears when every file is there.

Then point the single-file fields at the files, for example:

| WebUI field | path on the instance |
|---|---|
| Diffusion model | `models/bucket/diffusion_models/moss_image_base_int8_convrot.safetensors` |
| Text encoder | `models/bucket/text_encoders/qwen3.5_9b_int8_convrot.safetensors` |
| VAE | `models/bucket/vae/flux2-vae.safetensors` |
| Turbo LoRA (samples) | `models/bucket/MOSS-Image-Base-8-steps-dmd.safetensors` |
| Sampling LoRA (A LoRA file) | `models/bucket/moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors` (auto downloads the same file from Kijai's repo) |

- Rerun `bash scripts/vast/download_models.sh` (with `RULZ_MODEL_BUCKET` set) to fetch files you add to the bucket
  later; complete files are skipped.
- `RULZ_MODEL_INCLUDE="vae/* text_encoders/*"` limits the download to matching files and `RULZ_MODEL_DIR` changes the
  destination.
- A public bucket needs no token; a private one uses `HF_TOKEN` from your account environment variables.
- The script upgrades `huggingface_hub` on the instance if its version has no bucket support.

</details>

**Compiled kernels for every rental (`compile_cache`).** A run that compiles saves its compiled kernels, and the next
rental of the same GPU model can skip most of the first compile.

<details><summary>Reusing compiled kernels</summary>

- **Where they are saved:** `models/.rulz_compile/` (one file per torch, triton, GPU model, Python and operating
  system, about 16-18 MB for Qwen-Image 2.1).
- **To reuse them:** upload the file a rental made (its name ends in `-linux.bin`; one from a Windows PC is skipped on
  Linux) to your bucket's `.rulz_compile/` folder. The next rental of the same GPU model syncs it to
  `models/bucket/.rulz_compile/` and skips most of the first compile (see
  [torch.compile](#torchcompile-compile_model)).
- With `RULZ_MODEL_INCLUDE`, add `.rulz_compile/*` to its patterns.
- The WebUI also keeps torch's own compile caches under `/workspace/.cache`, so a restarted instance stays warm.

</details>

**In the WebUI on an instance** you see how full the disk is and how far a bucket download got.

<details><summary>What the WebUI shows on an instance</summary>

- The chip at the top right shows the free disk space ("vast.ai · N GB free"; the instance number is in its tooltip),
  and the Monitor's *Disk* tile and a warning banner tell you before a rental's fixed-size disk fills up.
- While the bucket download is still going, the Monitor says so and how much has arrived.
- Browse buttons open a browser of the instance's files, and every download button hands the file to your browser.

</details>

**Free disk space when you switch models.** On an instance, picking a different model opens *Free disk space?* when
other models are already downloaded. *Delete ticked* removes the ticked ones, and *Keep all* leaves everything as it
is. The home PC never shows any of this.

<details><summary>What it lists, and what it never offers</summary>

- **When it opens:** picking a model in the Train page's model list, a Wizard model card, or a typed path or repo id
  once you leave the box or press Enter.
- **Listed, each with its size:** the diffusers folders in `models/`, single files in Hugging Face's cache, model-link
  downloads, files sent from your PC and the large files of a bucket download.
- Models the code knows are ticked; link downloads, sent files, bucket files and unknown folders are not.
- **Never offered:**
  - what the new model needs, including its sampling model, text encoder and VAE;
  - what a waiting run in the queue needs;
  - face and body scorers, tokenizers and the compile cache;
  - anything still downloading or uploading.
- While a run, a LoRA test or a probe is going, nothing is deleted.
- When the trainer cannot tell what a model or a queued run needs, nothing can be ticked. *Don't ask again* turns the
  question off.
- The same list, with *Ask when I change models* to turn it back on, is on the Monitor (*Downloaded models*) and in
  the new UI's Settings (the drive icon beside the disk chip opens it); there the model set on the Train page is kept.
- A sent file cannot be downloaded again, so it is never ticked for you.
- Runs still waiting in your PC's Fleet queue are not known to the instance until they are sent, so their models are
  not kept for them.

</details>

**CPU quota.** The trainer caps PyTorch's CPU threads to what the instance may use.

<details><summary>Why the CPU threads are capped</summary>

- A vast.ai container can show every CPU of its host while its quota is smaller (24 CPUs shown, 11.5 allowed).
- PyTorch starts one thread per CPU it sees, and with too many threads its work on the CPU crawls: embedding 111
  reference faces with the gold face scorer (`face_provider: cpu`) took 19 min 38 s on such an instance against 53 s
  on one with room.
- The trainer reads the container's quota (cgroup `cpu.max`) at start and caps PyTorch's CPU threads to it, logging
  `CPU quota 11.5 CPUs: PyTorch CPU threads 24 -> 11`; a thread count you set yourself (`OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`) is kept.
- Since 3.18.0 face scoring (onnxruntime and OpenCV) follows the same cap and logs
  `CPU quota: face scoring uses N CPU threads`.
- The speed-up is not yet measured on a quota-limited instance.

</details>

**Stop the instance when the runs are done.** An instance bills while it sits idle. The Monitor's *Queue* section has
the switch *Stop this vast.ai instance when the runs are done*: three minutes after the last run ends with nothing
left in the queue, the instance stops itself. The GPU's billing ends, but **the disk and its storage charge stay**.

<details><summary>How the stop switch works</summary>

- "Ends" means finished, stopped or failed. *Start* on vast.ai brings the instance back with every file.
- The run strip counts the three minutes down; switching it off or starting a run cancels, **Kill** switches it off,
  and runs waiting in a paused queue keep the instance running. So does a LoRA test or a *Score sample folders* run: the
  three minutes start when it ends.
- It waits for a run to have run since you switched it on, so it never stops an instance you have only just opened.
- *Stop the instance now* does the same at once, after a confirmation.
- Both use `CONTAINER_API_KEY`, the key vast.ai gives every instance for itself (start, stop and destroy of that one
  instance); the WebUI only ever sends "stop".
- The switch is kept in `output/_autostop.json` and is switched off before the stop is sent, so a restarted instance
  does not stop again.
- If the stop fails, it is tried again after 1, 2, 5 and 10 minutes, then every 10 minutes. A channel with *A vast.ai
  instance could not stop itself after its runs* ticked is told once. A WebUI that restarts in that time goes on
  trying. Only when it cannot read when the instance started do the tries end, so stop the instance on vast.ai then.
- If vast.ai accepts the stop but the instance is still on after a minute, the switch shows on again and counts down to
  the next request: ten minutes after the last one, with nothing running or waiting. The owner is told once. Switching
  it off or **Kill** ends it, and the next start of the instance never stops because of it.
- The queue and the switch work with no browser open.

</details>

**Service control on the instance:** `supervisorctl status|restart rulztrainer`; its log is
`/var/log/portal/rulztrainer.log`.

<details><summary>The port, a fork or branch, and a ready-made image</summary>

- The service starts the WebUI with `--strict-port`: it listens on the port the portal forwards to (17870), waits up
  to 30 seconds for it and otherwise ends with an error in that log, instead of moving to the next free port, where
  the portal would never find it.
- `RULZ_REPO` / `RULZ_BRANCH` environment variables point the provisioning at a fork or branch.
- `Dockerfile` builds an image with the install baked in (`FROM vastai/pytorch:cuda-12.8.1-auto`, same supervisor
  wiring) for faster instance starts: build, push and use it as the template image; the provisioning variable is then
  unnecessary.

</details>

**Working on an instance from your own computer.** `scripts/vast/rulz_remote.py` reaches the RulZ AI Trainer on an
instance over ssh: its runs, logs and likeness probes, starting and stopping runs, and fetching their files.

- It is made for an AI assistant with a shell as much as for you: tell Claude Code that an instance is up and ask it
  to run a test, and it can start the run, watch it and read the probes itself.
- **You need** the `vastai` CLI with your API key and an ssh key added to your vast.ai account (Account -> SSH Keys).
- Nothing has to be installed on the instance, and an instance that is already running works as it is.

```bash
python scripts/vast/rulz_remote.py connect                  # find the running instance, test ssh, show its state
python scripts/vast/rulz_remote.py jobs                     # every run: step, loss, best probe
python scripts/vast/rulz_remote.py log my_lora -n 200       # train.log; --console for tracebacks, --grep REGEX
python scripts/vast/rulz_remote.py probes my_lora --last 5  # the likeness scores of the last probes
python scripts/vast/rulz_remote.py pull my_lora --what logs --what probes   # to ~/.rulz_vast/runs/<instance>
python scripts/vast/rulz_remote.py start --job test1 --from my_lora --set steps=300 --set probe_every=50
python scripts/vast/rulz_remote.py wait test1               # blocks until the run ends
```

| Command | What it does |
|---|---|
| `connect` | Finds the instance with the `vastai` CLI (`--instance ID` when several run) and tries its direct port, then vast's ssh proxy |
| `status`, `jobs`, `job NAME` | GPU, disk and queue; every run; one run's numbers |
| `log`, `probes`, `config NAME --diff OTHER` | Logs, likeness scores, and the settings two runs differ in |
| `pull NAME` | Copies `--what logs` (default), `probes`, `samples`, `maps` (training maps), `loras`, `best` or `all`, optionally of one `--step` |
| `start --job NAME` | Queues a run from `--from JOB` or a local `--config FILE`, with `--set KEY=VALUE` and `--preset`. `--dry-run` shows what would change and queues nothing |
| `wait NAME` | Blocks until the run ends (or `--step N`), riding out dropped connections. Exit status 0 finished, 1 failed, 2 `--timeout`, 3 unreachable |
| `stop`, `stop --kill`, `queue` | The WebUI's Stop and Kill; the queue, with `queue pause`, `resume` and `remove ID` |
| `ask save`, `ask sample` | Save now and Sample now: once, after the current step (the answer says when a full fine-tune saves); the run goes on |
| `sync` | Copies this checkout's code to the instance, to test a change before a release. It only adds and overwrites |
| `push PATH FOLDER`, `ssh -- COMMAND` | Copies files up (a dataset into `datasets`); runs anything in the install folder |

**The tool never rents, stops or destroys an instance, so an instance you leave running keeps billing.**

<details><summary>More about connect, pull, start, sync and push</summary>

- **`connect`:** `--wait 600` waits for one still installing; `--attach-key` adds your ssh key to an instance rented
  before you added it to the account.
- **`pull`:** files already here at their size and time are skipped, so it can repeat during a run (a LoRA of a run
  made again under the same name has the same size: its time tells).
- **`start`, the check:** with or without `--dry-run`, the settings get the trainer's full check first, so what
  training would refuse is refused here.
- **`start`, the name:** it refuses a job name in use, and a job folder that holds an earlier run's files (it names
  the next free name, `<job>_001`, `<job>_002` ... since 4.140.0; a folder whose run saved nothing is free; Send to
  vast.ai and the Fleet queue take that name for the run instead of failing).
- **`start --overwrite`** starts afresh under that name: the earlier run's folder is first moved aside to
  `<job>_replaced_<date-time>`, nothing is deleted (if it cannot be moved, nothing is queued).
- **`sync`** refuses while a job runs unless `--force`; `--restart-webui` restarts the WebUI on the new code.
- **`push`:** a pushed folder's hidden files and folders stay here, its `.rulz_cache` of latents and text features
  among them (it can be gigabytes, and the instance encodes its own); `--with-cache` sends them too.

</details>

<details><summary>What reading and starting touch, and its own files</summary>

- Reading changes nothing on the instance.
- A run started this way goes through the WebUI's queue, so it shows on the Monitor like one you queued yourself and
  waits its turn behind a running job, and Stop on the page stops it.
- Its own files (the route to the instance, the host keys, pulled runs) are in `~/.rulz_vast`; `RULZ_VAST_INSTANCE`,
  `RULZ_VAST_KEY`, `RULZ_VAST_DIR` and `RULZ_VAST_HOME` set the defaults.
- In Git Bash, set `MSYS_NO_PATHCONV=1` or paths like `/workspace/x` get rewritten.

</details>

### Rent a GPU and send a run there from your own computer (since 4.5.0)

The WebUI on your computer finds and rents a vast.ai instance, sends a run to it and brings the results back.

**You need** your vast.ai API key (`vastai set api-key <your key>` once, from https://cloud.vast.ai/manage-keys/) and
your ssh key on your vast.ai account (the rent dialog can add it). Nothing of this shows on an instance's own WebUI.

*Not tried yet on a real rental: it was built and tested against stand-ins, with only the reading calls (search,
credit, templates, instances) run against vast.ai.*

**Renting GPUs** (the **GPUs** page; in the classic UI the **Rent GPUs** tab)

- **Credit**: what is left, what bills now per hour and when the credit runs out at that rate.
- **Spend** (new in 4.20.0): what your rentals cost today, over the last 7 days and the last 30, per instance and per
  run.
- **Your instances**: Start, Stop and Destroy, each after a question that says what it costs or what is lost.
- **Search**: every filter of vast.ai's own search page and its nine sort orders, kept for next time. Search and Enter
  only look.
- **Favorite and ignored machines** (new in 4.34.0): the star on an offer marks its machine as a favorite, and
  **Ignore** hides that machine from every later search.
- **Rent** shows the price per hour and day, the disk, the template and how long the credit lasts with it, then rents
  on its red button.

<details><summary>Credit, search and rent in detail</summary>

- **Credit:** what bills now counts running instances and the disks of stopped ones apart. A chip at the top right
  shows it on every tab while anything bills: amber under 6 hours, red under 1. Traffic is not included.
- **Search filters:** rental type, number and model of GPUs, region and countries, container size, reliability,
  duration, secure cloud, unverified / incompatible / unavailable offers, static IP, CUDA, driver and Ubuntu versions,
  every price, GPU and machine range.
- **Rent, the price check:** right before the rent the offer is looked up again: one that is gone or costs more is
  refused.
- **Rent, the template:** templates are your own that set up RulZ AI Trainer, the newest first; without one the setup
  of `create_template.sh` is used.
- **Rent, the type:** on-demand and interruptible offers can be rented (an interruptible run can be paused when
  someone bids more); reserved ones link to vast.ai.
- A rent whose answer was lost is never sent again: your account is searched for it, and no other rent is possible
  until that is settled.

</details>

<details><summary>Spend: the estimate, the billed charges and the daily budget</summary>

- **Shown apart:** the idle time (an instance running with no run on it) and the disks of stopped instances, such as
  "4.2 h idle this week cost $3.10".
- **The estimate:** while the WebUI is open it notes your account once a minute in `ledger.jsonl` in the vast folder
  (`~/.rulz_vast`, or `RULZ_VAST_HOME`; no extra call to vast.ai) and adds up the hourly price over the time between
  notes: that is an **estimate**.
- The **Billed** column is vast.ai's own charges, read with one read-only request at most every 15 minutes
  (`charges_cache.json`); it is used whenever vast.ai answers, and the card says which one it shows.
- **Traffic** is only in the billed charges and in the credit-drop line (how far your credit fell this week, a top-up
  left out); the estimate leaves it out.
- **Gaps:** while the WebUI is closed nothing is noted: that time is a gap, listed on the card and not guessed (the
  credit drop and the billed charges still cover it).
- **A run's cost** is what its instance billed while the run was on it; two runs at once on one instance share it.
  Previous Runs shows it in the Where column of a vast.ai run.
- Set a **Daily budget** and, if you like, a number of hours the credit must last: Notifications sends
  `vast.ai spend passed your daily budget` once a day and `vast.ai credit is running low` once each time the credit
  drops under that many hours (choose them in the channel's list). The budget compares today's estimate.

</details>

<details><summary>Favorite and ignored machines in detail</summary>

- **Ignore** takes an optional note, such as "slow download".
- Favorites that match the filters come first; ignored machines drop out, with "N ignored · Show" to see them again
  and **Un-ignore**.
- **Your instances** has **Favorite** and **Ignore this machine** for a machine you already rent (the instance keeps
  running), and so has each Fleet card's **⋮** menu.
- The **vast.ai machines** card lists both, with the date, the $/hour seen and the note.
- The lists mark the machine (vast.ai's machine id), not the offer, and are shared with every RulZ app that rents on
  vast.ai: they live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`.
- A machine that becomes ignored after you searched is refused at **Rent**.

</details>

**Send to vast.ai** is a button beside the start button on the Train page. In the classic UI, **Run on: This PC |
vast.ai**, beside the buttons on Train, Dataset and Monitor and on the wizard's last page, turns the red button into
it. The dialog asks where (a running instance, a stopped one it starts, or a new one), then lists what goes up and what
it costs.

One send goes through these steps:

1. **Rent or start** the instance and wait until RulZ AI Trainer is set up there.
2. **Model files** that exist only on this computer go up.
3. **Datasets**: every folder the run reads goes up.
4. **The settings** are checked there and put into the Fleet's queue for that instance.
5. **The results** are downloaded, and then the instance is **stopped** (the default), **destroyed** or **left running**.

<details><summary>Each step of a send in detail</summary>

- **Progress** is shown in the dialog and on the Fleet tab. A send goes on when the dialog is closed, and after a
  restart of the WebUI.
- **Step 1** waits until vast.ai runs the instance, ssh answers and RulZ AI Trainer is set up there.
- **Step 2, which files:** your own fine-tune, a LoRA or state to carry on from. For each one you pick *Upload to the
  instance*, *Via a Hugging Face bucket* or, where there is one, *Use the standard file* the instance downloads
  itself. Uploads are resumable and checked with sha256.
- **Step 2, the bucket route** uploads to your bucket and the instance downloads from it over 16 connections; your
  Hugging Face token stays on this computer (the instance only gets a short-lived address). A default bucket can be
  saved; it is shown to confirm each time, and asked for when there is none.
- **Step 3** includes a race's folders, the regularisation folder and reference photos. A folder already there and
  unchanged is not sent again; a changed one goes beside it.
- **Step 4** rewrites this computer's paths in the settings. The run starts once everything is in place.
- **Step 5** follows the Fleet's download rules. **Destroyed** is only for an instance this app rented, only when
  every run ended well and every file but the resume states is here; otherwise it is stopped and says why.
- **Before the stop** a three-minute countdown with **Keep running** comes first, and nothing happens while anything
  runs, waits or downloads there.

</details>

**A send that fails** before its run starts stops the instance it rented or started (it never destroys it), unless
*Leave it running* was chosen. Renting, starting and destroying work only in a browser on the computer that runs the
WebUI.

**A machine this computer never reaches stops itself** (4.153.0), when it was rented with stop or destroy. The timer
never destroys a machine: **the disk of a stopped machine still bills until you destroy it.**

<details><summary>The watchdog and the start-up timer</summary>

- **The watchdog:** with stop or destroy a small watchdog on the instance stops it after 60 idle minutes (adjustable),
  so a closed computer does not keep the GPU billing; it needs the instance's own API key, and the send says when
  there is none.
- **The timer:** a machine rented with stop or destroy carries a timer in its own start-up: when this computer does
  not connect within the idle minutes chosen in the dialog (never less than 30), because it went off or lost its
  connection right after the rent, the machine stops itself and the send says so.
- Once the trainer is installed there the watchdog above takes over.
- The same timer runs again each time such a machine is started later, for as long as this computer does not connect;
  **Keep running** switches it off for good.
- While the Trainer is open and sees the machine, that counts as connected: one you start by hand and then leave idle
  keeps billing until you stop it.
- The timer never stops a machine on which a RulZ trainer is training or testing. Other work of yours there (a
  terminal, Jupyter, ComfyUI) it cannot see: leave the Trainer open while you do that.
- *Leave it running* and a rent from the Rent GPUs tab without a run have no timer, and the dialogs say so.
- The dialogs also say when the timer cannot be added to your own vast.ai template (its start command is too long, or
  is not a shell script), and when a stopped machine you start has none.

</details>

`python scripts/vast/rulz_market.py search|account|templates|instances|rentals` prints the same as JSON (it only reads).
The rules all of this keeps to are in [docs/vast-send-contract.md](docs/vast-send-contract.md).

### Several instances at once: the fleet

`scripts/vast/rulz_fleet.py` and the WebUI's **Fleet** tab treat every instance you have running as one fleet, from
your own computer. Run the WebUI here (`python webui.py`, no GPU needed for this tab) or the command line; both read
and write the same files in `~/.rulz_vast/fleet`. The tab is not shown when the WebUI runs on an instance.

![The Fleet tab: the vast.ai fleet card and two instances](docs/screenshots/06-fleet.png)

- **One page for every instance.** Each instance has a card with its run, cost, last likeness probe, disk and GPU.
- **A queue over the instances.** A queued run goes to the first instance with nothing running and nothing waiting in
  its own queue, and when an instance finishes its run it takes the next one.
- **A race split over instances.** `--split` deals a race's configurations over the instances, one part each.
- **Every run on record.** Each run seen on any instance is kept with its settings, numbers, probe scores, thinned
  loss, time and cost, also after the instance is destroyed.
- **Downloads, each kind by its own rule:** *never*, *when the run ends* or *while it runs*.
- **Resume points off the instance (since 4.21.0).** The newest training state comes down too, so a lost run can go on
  here or on an instance.
- **Watches.** A watch raises an event when a number goes above or below a value.
- **Each instance's own controls.** Open its WebUI, update RulZ AI Trainer there, or reboot it.

<details><summary>The cards and the runs on record</summary>

- **A card** shows its run, progress, loss, time left, cost so far, the last likeness probe, a small loss and likeness
  chart, disk and GPU.
- *Find instances* asks vast.ai which instances are running; new RulZ AI Trainer ones join by themselves, stopped and
  destroyed ones are marked.
- **Runs on record:** runs already on an instance when it joins are listed too.
- Tick two or more and *Compare* charts them together: face, body, combined and loss, then (since 4.3.0) their region
  sweeps by region, training pictures solid and held-out dashed, from each run's downloaded logs, then the probe
  images.

</details>

<details><summary>The queue: datasets and starts</summary>

- A run can be tied to one instance.
- A local dataset folder can be sent first when the instance does not have it; the settings' paths into that folder
  are pointed at `datasets/<name>` there.
- The folder is unpacked beside the datasets and moved into place once whole, so a dropped connection leaves no half
  dataset to be taken for sent.
- A note of what was sent (each file's name, size and time) goes with it: a folder changed here since (captions fixed,
  pictures added), or another folder of the same name, goes beside the old copy as `datasets/<name>_<8 hex>` (a run
  there may still be reading the old one) and the run reads that.
- A start whose connection drops is not sent again when the instance has the run queued or running.
- A run an instance refuses is offered to the others, and one refused by all is set aside with the reason.

</details>

<details><summary>The queue: files of this computer that a run names</summary>

- **Which files:** model and reference files named by a path on this computer (a sampling LoRA, a turbo LoRA, a model
  file, a soup file, a reference file outside a sent folder) in the Train tab's settings, in a config file or typed
  under Changes (`--set`), and those settings' regularisation folder.
- **Where they go:** they are uploaded to `models/sent/<12 hex>/<name>` (the folder to `datasets/<name>`) on the
  instance before the run starts, and the settings read them there.
- **You confirm first:** they go only after you confirm the list of full paths and sizes (the tab asks; `queue add`
  refuses with the list until you add `--upload-local-files`, and with it prints the list before queuing and returns
  it as `uploads`).
- **Not sent:** a file already there is not sent again, a file that is that setting's standard download is left to the
  instance to download, and a file changed since the run was queued is refused (queue it again).
- **A past run's settings** (*Settings from: A past run's settings*, *A past Fleet run* in the new UI, run again from
  History, `--from`) were written by the instance, so they never upload files of this computer and nothing in them is
  looked up here. A path with a drive or a network share in them is refused by its text, and you pick the file on the
  Train tab or type it under Changes instead; any other path in them is the instance's own.
- A file this computer sent for that run before goes along again only once you confirm the list (History's Queue again
  on the Fleet now asks too); a continue sends its settings as they are and takes no file along.
- **Never uploaded:** a drive, your home folder or a folder holding it.
- **Network paths:** a network path (`\\host\share\...`) is refused by its text and never looked up, since asking for
  it would reach that host: copy the file to this computer first.
- A path with a drive that is not on this computer is refused when the run is queued; relative paths are still read on
  the instance.

</details>

<details><summary>A split race</summary>

- On the tab it is *Split a race over the instances*.
- A part with one configuration trains as a plain run with that row's settings, a part with several as a race among
  them; the parts form a group that is compared by best likeness (`group NAME`, or the run's details on the tab).
- Each part is a full run, so nothing is dropped across instances.
- A relay (`race_follow`) cannot be split: every configuration continues from each round's winner.

</details>

<details><summary>Downloads: the rules and the save folder</summary>

| Kind | Default rule |
|---|---|
| Logs and settings, probe images | while it runs (every 300 s by default) |
| Sample images, training maps, the best LoRA | when the run ends |
| Every LoRA / checkpoint | never |
| Training state (newest) | automatic, see the next box |

- A single run can have its own rules.
- Files land in `~/.rulz_vast/runs/<instance>/<job>`, each fetched once at its size.
- **Change save folder** on the Fleet tab puts downloads somewhere else (another drive, say).
- It offers to move what is already downloaded there or to start fresh; a move copies, checks every file, switches,
  and only then deletes the old copy, and one that stops half way can be resumed or cancelled.
- Downloads are paused while a move runs.

</details>

<details><summary>Resume points: download, continue, and what is refused</summary>

- *Training state (newest)* is a download kind of its own.
- The default (*Automatic*) is *While it runs* every 30 minutes for interruptible rentals, and *When the run ends*
  otherwise; pick *Never* to keep states on the instance (before 4.78.1 the card showed *Never* while Automatic was in
  effect, so the state still came down at the end).
- A state is about three times the LoRA, because it keeps the optimizer as well as the weights, and each download is
  traffic off the instance.
- **When a state is on this computer,** **Past runs** and a vast.ai row of **Previous Runs** offer three buttons:
  - *Continue on this PC* fills the Train tab with this PC's model and dataset paths (check them) and the same job
    name, and does not start training; settings the instance wrote (no config kept from your own Send) that name a
    network path are not opened.
  - *Continue on an instance* asks you to pick an instance, then queues the run there from that downloaded state.
  - *Continue on the same instance* is shown when the run was lost and its instance is known, and asks that instance
    to carry on from the state still on it.
- **By itself:** the fleet also continues a lost run on that same instance by itself, at most 3 times, and never after
  Stop, Kill or a finished run.
- **Safety:** a state downloaded from an instance is read only with PyTorch's safe loader, including when uploaded to
  another instance; if that cannot read it, it is not loaded.
- An unmarked state that cannot be read safely is also refused unless you trust an older state made on this PC and set
  `RULZ_ALLOW_UNSAFE_STATE=1` before starting.
- A run that saved no training state has nothing to download at the end; races and full fine-tunes do not download
  resume states.
- **Resuming refuses** a state trained as a different:
  - model, network, rank, LoKr factor, OFT block size, BOFT stages, DoRA or target groups;
  - DeLoRA's or HRA's `adapter_native.safetensors`;
  - for a PSOFT run also its scale vectors and orthogonal setting (those and the rank are refused again when the state
    loads, whatever `resume_force` says; its SVD settings may differ: the state's own basis is used).
- *Resume even when the model, rank or targets differ* (`resume_force`) makes those warnings.
- The model family and target groups are checked again after automatic model detection.
- A different transformer file or quantization only warns, so a run trained int8 on an instance can continue here on
  nvfp4.

</details>

<details><summary>Watches: the numbers and how they fire</summary>

| Of | Numbers |
|---|---|
| A run | `step`, `progress`, `loss`, `avg_loss`, `lr`, `grad_norm`, `eta`, `elapsed`, `step_time`, `cost` |
| Its last probe | `face`, `body`, `combined` and their `_ema`, `best`, `since_improve`, `copy`, ... |
| The machine | `disk_free_gb`, `gpu_temp`, `gpu_util`, `gpu_mem_mb` |

- It fires once per run, or with `--repeat` every time the number comes back to that side.
- `wait` blocks until a watch fires or a run ends and prints the events, so an AI assistant sets its lines, starts
  `wait` in the background and is woken by the event instead of checking by hand.

</details>

<details><summary>An instance's own controls</summary>

- *Open WebUI* on a card opens that instance's RulZ AI Trainer page in a new tab, signed in through vast.ai's Instance
  Portal (the link carries the portal's token, as vast.ai's Open button does; it is asked of the instance each time
  and never kept).
- ***Update RulZ AI Trainer…*** (in the card's **⋮** menu) first shows the installed and the newest version (the
  `app/rulz-trainer` branch the instance was cloned from) and anything changed on the instance. Then it puts the
  newest code in place, installs the requirements when they changed, renews the WebUI's supervisor files and restarts
  the WebUI.
- The update waits while a run is going, and a dropped connection does not stop it half way (`output/_update.log` on
  the instance says how it went).
- *Reboot the instance…* has vast.ai stop and start its container (`vastai reboot instance`): the disk is kept and the
  GPU stays yours, a run going there is killed (the dialog says so first), and the fleet waits up to 15 minutes for it
  before calling it out of reach.
- *Favorite this machine…* and *Ignore this machine…* (new in 4.66.0) put the machine the instance runs on in the
  shared list of favorite and ignored vast.ai machines (an optional note; the same list as the **Rent GPUs** tab, see
  *Favorite and ignored machines*), and take it off again.
- The instance itself is not touched: it keeps running, billing and taking queued runs.
- The card's title shows **Favorite machine** or **Machine ignored**.

</details>

```bash
python scripts/vast/rulz_fleet.py instances --refresh      # find the running instances
python scripts/vast/rulz_fleet.py status                   # every instance, its run, the queue, the watches
python scripts/vast/rulz_fleet.py queue add --job t1 --from my_lora --set steps=300
python scripts/vast/rulz_fleet.py queue add --job race1 --config race.yaml --split --push C:\sets\anna
python scripts/vast/rulz_fleet.py download probes=during loras=end --every 300
python scripts/vast/rulz_fleet.py watch add avg_loss above 0.5 --note "diverging?"
python scripts/vast/rulz_fleet.py daemon                   # keeps looking (or keep the WebUI open)
python scripts/vast/rulz_fleet.py wait                     # blocks until a watch fires or a run ends
python scripts/vast/rulz_fleet.py runs --last 20           # past runs; run KEY for one, group NAME for a split race
python scripts/vast/rulz_fleet.py update 1234 --check      # installed and newest RulzTrainer; update 1234 installs it
python scripts/vast/rulz_fleet.py reboot 1234              # vast.ai stops and starts its container
python scripts/vast/rulz_fleet.py webui 1234 --open        # its own WebUI in this computer's browser, signed in
```

| Command | What it does |
|---|---|
| `instances --refresh`, `add ID`, `remove ID` | The fleet's instances. `disable` / `enable ID` stop and resume looking at one; `hold` / `accept ID` keep the queue's runs off it or let them back |
| `status`, `metrics` | Everything in one look; the numbers a watch can read, with each instance's values now |
| `queue`, `queue add`, `queue remove ID`, `queue move ID --delta N`, `queue pause` / `resume` / `clear` | The fleet's queue (the options of `add` are in the box below) |
| `runs`, `run NAME`, `group NAME` | The history (`--state`, `--job`, `--instance`, `--group`); one run (`--full` with settings and loss, `--forget` drops it); a split race's parts, best first |
| `download [KIND=RULE ...]`, `pull NAME --what KIND` | The download rules (`off`, `end`, `during`; kinds `logs`, `probes`, `samples`, `maps`, `best`, `loras`, `states`, which also takes `auto`), for all runs or `--run NAME`; a download now |
| `watch add METRIC above/below VALUE`, `watch list`, `watch remove ID` (or `all`) | Watches, with `--job PATTERN`, `--instance ID`, `--repeat`, `--note` |
| `wait`, `events` | Blocks until an event that needs a look (`--on KIND` picks others, `--timeout S` exits 2); the list of what happened. Each reader (`--reader NAME`) is given every event once |
| `daemon`, `tick` | The loop that does the work; one look |
| `stop NAME`, `stop NAME --kill` | The WebUI's Stop or Kill on the instance that runs that job |
| `ask save NAME`, `ask sample NAME` | Save now or Sample now of that job: once, after its current step; the run goes on |
| `update ID`, `update ID --check` | The instance's RulZ AI Trainer to the newest, its WebUI restarted. `--discard` replaces files changed there (by `rulz_remote.py sync`), `--force` updates under a running job, `--reinstall` installs the requirements anyway |
| `reboot ID` | vast.ai stops and starts its container. `--kill` even while a run goes (it is killed, no final save); `--force` past every guard (a run, an update, a run being sent, a reboot under way) |
| `webui ID` | The address of its own WebUI with the portal's sign-in token; `--open` opens it in the browser here |

<details><summary>More about remove and queue add</summary>

- **`remove ID`** changes nothing on vast.ai; since 4.142.0 a run still going there is recorded as lost (nothing
  watches it any more) and is taken up again if the instance is added back while it goes.
- **`queue add`** takes `--job`, `--config FILE` or `--from JOB[@INSTANCE]`, `--set KEY=VALUE`, `--preset`,
  `--instance ID`, `--push FOLDER`, `--split [PARTS]`, `--download KIND=RULE`, `--overwrite` and
  `--upload-local-files`.
- **`--upload-local-files`** sends the files of this computer the run names, after printing their paths, kinds and
  sizes, which the JSON answer also lists under `uploads`; without it a run that would upload any is refused with that
  list.
- **The check:** `queue add` runs the trainer's own checks on a reachable instance first (`--no-check` skips them).

</details>

**What to keep in mind**

- Something has to keep looking for the queue, the downloads and the watches to work: the WebUI on your computer,
  `daemon`, or a `wait` while it blocks.
- Only one of them looks at a time (a lock file); the others read what it wrote.
- Like `rulz_remote.py`, the fleet never rents, stops or destroys an instance (it reboots one, or updates its RulZ AI
  Trainer, only when told to). A run it starts goes through that instance's own WebUI queue.
- **An instance left running keeps billing.**
- **An instance's disk goes with the instance:** what the rules have not downloaded by then is gone.

## Running on Google Colab

Since 5.1.0 a run can also train on a GPU of [Google Colab](https://colab.research.google.com/), with free or paid
compute units (Google AI Pro has some each month). Your PC packs the run into Google Drive, a notebook in your browser
trains it, and your PC copies the results back.

It was tested with stand-ins for Drive, the notebook and the trainer; **no run on real Colab has been made yet**.

1. Install [Google Drive for desktop](https://www.google.com/drive/download/) (without it, upload the package at
   drive.google.com yourself).
2. Set the run up on Train as usual, then press **Google Colab** (beside *Send to vast.ai*; in the classic UI beside
   *Run on*) and **Pack the run**.
3. When Drive has uploaded it, press **Open the notebook**. Pick a GPU under *Runtime > Change runtime type*, then
   *Runtime > Run all*, and allow access to your Drive.
4. If Colab ends the session, open the notebook and press *Run all* again: the run goes on from its newest state on Drive.
5. Back in the same window, **Copy to this PC** copies the run into the output folder.

<details><summary>Where the files go, and what the notebook does</summary>

- **The package:** one file with the settings, the datasets and your own model files goes to
  `My Drive/RulzTrainer/runs/<job>.rulzrun.zip`. A name that is taken gets a number.
- **The notebook** ([RulzTrainer_Colab.ipynb](scripts/colab/RulzTrainer_Colab.ipynb)) installs the trainer, trains the
  newest package (or the one you name) and copies LoRAs, samples, logs and the newest training state to
  `My Drive/RulzTrainer/output/<job>/` every two minutes.
- Stopping the training cell once saves and ends the run.
- **Copy to this PC:** a run here with the same name is never written over, and neither is one you trained further
  here.
- Without Google Drive for desktop, download `RulzTrainer/output/<job>` at drive.google.com first and unpack it into
  the `output` folder beside the package's `runs` folder.

</details>

Limits, and what to know:

- **Colab ends sessions.** At most 12 hours at a time (up to 24 with Pro+ and compute units), sooner when idle or out
  of units.
  - A run goes on from its newest state on Drive, so keep *Save training state* on with a save every few hundred
    steps.
  - A configuration race and a full fine-tune keep no such state and start again.
- **Compute units.** With `RELEASE_GPU_WHEN_DONE` ticked in the notebook (the default) the session is ended as
  soon as everything is on Drive, also after a failed training, so no units go to an idle GPU.
- **Room on Drive.** The package and the results both need it (15 GB without a storage plan).
  - When Drive is full, training goes on and the notebook says what could not be saved. Delete old packages in
    `RulzTrainer/runs` yourself.
- **Tokens.** No token or password is ever put into a package. For gated or private downloads add Colab secrets (the
  key icon in the notebook): `HF_TOKEN`, `CIVITAI_TOKEN`, and `RULZ_ZIP_PASSWORD` for a protected dataset zip.
- **Zip datasets.** A dataset that came from a Hugging Face zip is downloaded by Colab itself and not copied to Drive,
  unless its files changed on this PC; with a password it is then refused. Any other dataset is in the package as
  plain pictures.
- **One run at a time**, on one GPU. A set of several seeds is not packed.
- **The GPU.** Pick one with enough memory for the model ([VRAM guidance](#vram-guidance-16-gb-cards)): the free T4
  has 16 GB and no bf16 in hardware, so an L4 or A100 is the better choice for the large models.
- **Where the window is:** on this PC only, and not on a vast.ai instance.

## How it trains

MOSS-Image is the example below; each model uses its own VAE, text encoder, blocks and LoRA targets (see its own
section) and samples with its own turbo LoRA by default where it has one
([Turbo LoRA for samples](#turbo-lora-for-samples)).

- **Caching first.** The VAE encodes every image and the text encoder every caption once, into
  `<dataset>/.rulz_cache`. Then the encoders are unloaded, and training only holds the DiT and the LoRA.
- **Flow matching loss** on noise levels (timesteps) drawn from a curve you can choose.
- **LoRA** on the DiT's attention and feed-forward layers, in all blocks or the ones you pick. The text encoder stays
  frozen.
- **Samples** use MOSS-Image's turbo LoRA by default (8 steps, CFG 2 in a new setup; 12 steps, CFG 1 in one saved before
  5.32.0: [Preview recipe](#preview-recipe-fizgig-or-classic-preview_recipe)).

The settings of this section and their defaults:

| Setting | Default | What it does |
|---|---|---|
| `folder_repeats` | off | Repeats from folder names such as `10_portraits` |
| `caption_lines` | off | One caption per line of the `.txt` file |
| `skip_unreadable_images` | off | Trains without pictures that are cut off; off stops and names them |
| `lr_scheduler`, `warmup_steps` | `constant`, 50 | How the learning rate changes over the run |
| `adam_beta1`, `adam_beta2`, `adam_eps` | 0.9, 0.99, 1e-8 | AdamW's own numbers |
| `timestep_sampling`, `timestep_shift` | `logit_normal`, 1 | Which noise levels are trained most |
| `resolution_shift` | off | More noise for larger pictures |
| `timestep_buckets` | 0 (off) | Spreads the drawn noise levels evenly |
| `high_noise_downscale` | 0 (off) | Smaller latents on high-noise steps (experimental) |
| `clean_share` | off | The share of steps where faces and fine detail are refined |
| `loss_type` | `mse` | `band` weighs detail bands by what the noise left visible (experimental) |
| `lora_blocks` | all blocks | Which blocks get a LoRA |

<details><summary>Caching images and captions</summary>

- On the first run the Flux2 VAE encodes every image into normalized 128-channel latents (2x2 patchified, batch-norm
  normalized exactly as the reference pipeline does), and the Qwen3.5-9B text encoder embeds every caption through the
  chat template.
- Captions are encoded up to 16 at a time (after AI-Toolkit), shortest first so a batch pads little, and at most about
  4,000 padded tokens per pass, so long captions go fewer at a time. One prompt at a time leaves a big text encoder
  waiting on kernel launches most of the time.
- Each caption is padded on the right and cut back to its own length, which gives it the same features as encoding it
  alone (the text encoders are causal), for every model.
- A batch that runs out of GPU memory is split in half and retried, after the memory the failed batch held is given
  back.

</details>

<details><summary>How pictures and caption files are read</summary>

- **Hidden files and folders** in a dataset never train: a name starting with "." (a NAS's `.thumbnails` or
  `.@__thumb`, macOS's `._` copies, a tool's cache), like `.rulz_cache` and `excluded_by_look` (after OneTrainer).
- **Transparent pictures** (cut-out PNGs) are laid on white wherever a picture is read: training, face and body
  scoring, region maps, Isolation's side-by-side pictures, the copy check and thumbnails (after Fizgig 9.0.3).
  - A plain conversion to RGB kept whatever colour the transparent pixels store, often black, so the LoRA learned a
    background nobody sees.
  - A transparent picture's latents are named apart from those cached before, so they are encoded again once.
- **Colour profiles and 16-bit pictures.** A picture with an embedded colour profile other than sRGB (Display P3 from
  a phone, Adobe RGB, ProPhoto, a CMYK print profile) is converted to sRGB with littleCMS, so it trains as bright as
  it looks; a 16-bit or 32-bit grey picture is scaled to 8 bits over its range instead of clipped to white (after
  Fizgig 9.7.4).
  - Only those pictures' latents are encoded again once; every other picture keeps its cache.
- **Caption files** can be UTF-8 (with or without a byte-order mark), UTF-16 or UTF-32 with one (PowerShell's `>`,
  Notepad's "Unicode") or Windows-1252: each is read as what it is, and captions are written as UTF-8.

</details>

<details><summary>Repeats from folder names, and one caption per line</summary>

- **Repeats from folder names** (`folder_repeats`, off by default): a picture in a sub-folder named `<N>_<name>`
  (kohya's `10_portraits`) trains N times per epoch, times its dataset's own repeats.
  - The nearest such folder below the dataset folder counts (`10_a/3_b` gives 3); the dataset folder's own name never
    does, and nor does the regularisation set. The log lists each folder's repeats.
- **One caption per line** (`caption_lines`, off by default): each non-empty line of a `.txt` caption is its own
  caption, each with the trigger word and its own cached text.
  - Every time the picture trains one line is drawn at random (from the run's seed, so a resumed run draws the same).
    Face and bust crops get every line too.
  - JSON captions, video clips and the regularisation set keep one caption; where one caption is needed (Isolation's
    pull-back caption, the loss watch, probes) the first line is used.

</details>

<details><summary>Pictures that cannot be read</summary>

An interrupted copy or upload leaves a picture cut off halfway. Its header is whole, so the folder scan takes it.

- Before a run loads the model, it decodes every picture whose latents are not cached yet, on the CPU. Control pictures
  and the regularisation set are checked too. A picture that is already cached is not read again (with **Force
  re-cache** all of them are). A picture whose EXIF block alone is damaged counts as unreadable too, since training
  turns pictures by it.
- By default the run then stops and names all of the pictures that cannot be read, not one per start.
- With **Skip unreadable pictures** (`skip_unreadable_images`, off by default; after OneTrainer's Skip Corrupt Images)
  it leaves them out and lists them in the log. This happens before the face analysis, the held-out photos, the buckets
  and the loss watch are made, so all of those only count what trains.
  - A pair goes when either of its two pictures cannot be read.
  - Likeness references that cannot be read are left out as well. One of them would else turn the score off. References
    that are pictures of the dataset are not decoded again for this; others are decoded once at each start.
  - A dataset (or regularisation folder) with no readable picture left still stops the run.
- The check reads each new picture once more. Measured on a 4-core CPU, one picture at a time: 94 ms for a 12-megapixel
  JPEG, 46 ms for a 1024 px PNG, shared over up to eight threads.
- Damage that still decodes is not found: a JPEG or WebP with wrong bytes in the middle opens with wrong colours.
- Large photos train: a phone's 200-megapixel photo is read. Only a picture of 420 megapixels or more is refused.
- A picture whose header cannot be read is left out with a warning by the scan, as before, whatever the setting. A
  control picture without a readable header counts as unreadable instead: it stops the run, or its pair is left out with
  the switch on.

</details>

<details><summary>Learning-rate schedule and warm-up</summary>

`lr_scheduler` and `warmup_steps` are on the Train tab, under Optimization.

| `lr_scheduler` | What the rate does |
|---|---|
| `constant` | keeps the rate |
| `cosine`, `linear` | fall from it toward 0, reaching it at the end of the run (the last update comes one step before that point, so it sits a little above) |
| `rex` (Chen et al. 2021, [arXiv 2107.04197](https://arxiv.org/abs/2107.04197)) | falls as `(1 - z) / (0.5 + 0.5 (1 - z))`, `z` being the share of the steps after the warm-up already done: it stays above linear for most of the run and drops fast at the end |
| `cosine_restarts` | splits the steps after the warm-up into `lr_cycles` (default 1, which is the plain cosine) cosine falls, each starting again at the full rate |

- **A floor:** `lr_min_factor` (0 to 1, default 0) lifts the end of `cosine`, `linear`, `rex` and `cosine_restarts` to
  `learning_rate x lr_min_factor` instead of 0 (every factor `f` becomes `lr_min_factor + (1 - lr_min_factor) f`);
  `constant` ignores it.
- **The warm-up** climbs linearly over `warmup_steps` (default 50). `warmup_fraction` (0 to 0.5, default 0 = off)
  instead sets it to `round(warmup_fraction x steps)` and replaces `warmup_steps`, and the log says which one is used.
- A `warmup_steps` of 1 is one step, never read as a share.
- **The self-tuning optimizers** (Automagic 3 and 5, Keel, ProdigyPlus) ignore all of this and say so in the log.
- **Unmeasured:** the new schedules are unmeasured here: race them against `cosine` (`lr_scheduler`, `lr_min_factor`
  and the others are race settings).

</details>

<details><summary>AdamW betas</summary>

- `adam_beta1` 0.9, `adam_beta2` 0.99, `adam_eps` 1e-8; `adamw` and `adamw8bit` only. Other optimizers ignore them and
  the log notes it when they are changed.
- 0.99 for the second moment is RulZ's own default and what it always used; PyTorch's and OneTrainer's default is
  0.999, which averages the squared gradient over a longer stretch.
- Which one is better for LoRA training here is untested: race `adam_beta2` 0.99 against 0.999.

</details>

<details><summary>Timesteps and resolution shift</summary>

**Timesteps**

- `logit_normal` (mean/std), `sigmoid` (scale) or `uniform`, with an optional `timestep_shift`.
- `logsnr` is the style-friendly sampler ([arXiv 2411.14793](https://arxiv.org/abs/2411.14793), via musubi-tuner): the
  log signal-to-noise ratio is drawn from N(`logsnr_mean`, `logsnr_std`), -6 and 2 as the paper recommends, so most
  steps are very noisy (median sigma about 0.95), where a style's colours and strokes are learned.
- It is meant for style LoRAs; RulZ AI Trainer's `style` mode tilts the same way more gently.

**Resolution shift** (`resolution_shift`, off by default)

- **What it does:** the way FLUX-style samplers shift their noise levels by image size ("dynamic shifting"), for
  training. Every mode but `reference` draws as it always did, then its sigmas go through
  `s' = e^mu * s / (1 + (e^mu - 1) * s)`, where mu grows with the image's token count (one token is a 16 px cell).
- **Why:** a larger picture is noisier at the same sigma, so it needs more of its steps at high noise; community
  reports (OneTrainer's Discord) say 1024 px barely learns without a higher shift.
- **The default mu** is FLUX / SD3's line, 0.5 at 256 tokens (256 px a side) to 1.15 at 4096 (1024 px), a shift of
  x1.9 at 512 px and x3.2 at 1024 px.
- **Own mu:** Krea 2, Qwen-Image 2.1 and FIBO use their sampler's own mu (Qwen's is 0.5 to 0.9 at 8192 tokens), FLUX.2
  Klein its `flux2_shift`, Ideogram 4 its pipeline's `0.5 + 0.5 ln(pixels / 512^2)`.
- **With other settings:** it multiplies with `timestep_shift` (order: mode, `timestep_shift`, resolution shift, then
  `sigma_min` / `sigma_max`), and the logit mean / std, `timestep_buckets` and the likeness curriculum keep working.
  `clean_share` counts its steps after the shift, at each batch's size.
- **Ignored by:** `reference`, which already carries the model family's own shift (the run warns), and SDXL,
  MiniMax-H3-Image and Ostris MGIT, which train on the model's own noise levels.
- **The Training wizard** turns it on for Krea 2, Qwen-Image 2.1, FLUX.3 Klein, MOSS-Image, Ideogram 4 and FIBO 2,
  except for a style and where it picks `reference` (a character on MOSS-Image).
- **Unmeasured here:** race it against off on your own data.

</details>

<details><summary>Timestep buckets</summary>

- `timestep_buckets` (0 = off), after musubi-tuner's `num_timestep_buckets`.
- Free draws land on the sampling curve by luck: 10 of them cover only about 6.5 of its 10 tenths on average, so a
  short run or a small dataset can train some noise levels twice and miss others.
- With `timestep_buckets: N` the curve is cut into N equal slices and every N draws in a row take one from each, in
  shuffled order.
- Each draw still goes through the mode's own curve, so the curve's shape is unchanged (along with `timestep_shift`,
  `sigma_min` / `sigma_max` and `clean_share`); only the luck is gone.
- **N:** 10 to 20 is a usual start. The deck runs over the whole run rather than per epoch, so every N draws are
  even whatever the epoch length.
- **Combinations:** with `keel_pair_sigma` each step takes one card. The `reference` sampler draws the model
  family's own way and is not bucketed (the run logs a warning).
- **Resume and race:** a training state saves the deck, so a resume continues it. It is a race setting, so race
  `timestep_buckets: 10` against `0` on your own data; 16 buckets scored below plain on one seed of one set.

</details>

<details><summary>Smaller latents on high-noise steps (experimental)</summary>

- `high_noise_downscale` (0 = off, 0.5 to 0.95), after arXiv 2608.04448; untested here on a GPU.
- **The idea:** above a high noise level the fine detail is buried in the noise.
- **What it does:** a batch whose sigmas are all above `high_noise_sigma` (0.05 to 0.95, default 0.5) trains on a
  second cached latent of each picture whose edges are `high_noise_downscale` of its bucket's (pixel downscale, then
  VAE encode).
- **From when:** once the first `high_noise_from` share of the run's steps (0 to 0.9, default 0.25) has trained at
  full size. The sigma draw, the loss and the optimizer are unchanged.
- **The paper's numbers**, not measured here: 1024 to 896 (0.875) at sigma above 0.5 from 25% of the steps cut training
  time by 14.6% with the LoRA close to a full-size run, measured on Anima LoRAs only.
- **Cost:** a second latent cache per picture, so more caching time and disk.
- **Full size regardless:** batches that use features needing the full-size grid (face or identity losses, id or
  body alignment, attention localization, `background_kept`, element boost, LoRA Isolation pairs or DOP, edit
  references, clips, sound) train at full size. The region-weighted loss, region sweeps, held-out photos and Keel
  without its face gain do not hold a batch back.
- **In the log:** until the start each step line names the step the small latents start after; from then on it counts
  the batches and says why the others stayed at full size. A setting that blocks the whole run is named at the start.
- **Set Steps to what you will run:** the full-size share is a share of the planned steps, so a run planned at 50000
  steps and stopped at 4000 never reaches it.
- **Where:** the Train tab's Timesteps and noise group; the sigma and the full-size share show once the downscale
  is above 0.

</details>

**Clean-end share** (`clean_share`, after Fizgig's MOSS-Image "Slide"; off by default) sets the share of training
steps at the clean end, where sigma is below 0.5 and faces and fine detail are refined, and it can change by epoch.

<details><summary>Clean-end share: the notation</summary>

- **Where the curve starts.** RulZ AI Trainer's default logit-normal puts 50% of steps there, MOSS's own pretraining
  curve (`timestep_sampling: reference`) about 11%.
- **How it hits the target.** The sampled curve is moved along the logit axis until the share is hit after
  `timestep_shift`, `resolution_shift`, `sigma_min` / `sigma_max` and the 1000-step grid; its shape stays. The run
  logs each change.
- **Notation** (Fizgig's; percentages, and 1-based epochs of the run's image queue, or rotations of a full fine-tune):

| Value | Meaning |
|---|---|
| `40` | 40% all run |
| `75:5:40` | 75% for 5 epochs, then 40% |
| `60:7:30:15` | 60% until epoch 7, sliding in a straight line to 30% by epoch 15 |
| `60:7:30:8:3` | 60% until epoch 7, 30% at epoch 8, then 60% with every 3rd epoch at 30% at half the learning rate (Fizgig's MOSS default until 8 November 2026, the WebUI's *Slide* button) |
| `11:7:40:8:3` | 11% until epoch 7, 40% at epoch 8, then 40% with every 3rd epoch at 11% at half the learning rate (Fizgig's MOSS default since 10 November 2026, for Muon: *Slide Muon*) |
| `11:4:30:8:2` | a full fine-tune's: the model's own ~11% until rotation 4, sliding to 30% by rotation 8, then 30% with every 2nd rotation at 11% at half the learning rate (*Slide FT*) |
| `16.67,75,33.33,75,50,75` | one share per epoch, separated by commas, the last held to the end, every epoch at the full learning rate (since 3.15.0; this one is Fizgig's MiniMax-H3-Image Likeness optimization) |

- **The fifth number.** After the slide, every epoch trains at the higher of the two shares and every Nth one at the
  lower, whichever share comes first, at half the learning rate: those epochs reset structure, but at the full rate
  they cost likeness each time.
- A full fine-tune counts rotations (a cycle of every window), so each window of a rotation trains at the same share
  whatever the card holds.

</details>

<details><summary>Clean-end share: what Fizgig measured, and what is unmeasured here</summary>

- **What Fizgig measured.** On MOSS-Image, against MOSS's own ~11% curve and on its hardest dataset, Slide was the
  best of eight schedules.
  - It led from epoch 12 and still held 71% likeness at epoch 60. A sudden drop from 75% to 40% dipped likeness two
    epochs later.
  - `60:7:30:8:3` then held likeness about 5 points over `60:7:30:15:2` from epoch 9 to 20 on a 53-photo dataset.
- **Fizgig's default has since moved, for Muon.** Its MOSS presets now train on Muon, which it says trains differently
  enough from AdamW that the old order was no longer the best.
  - On 8 November 2026 the default became the reverse, `30:7:60:8:3` (composition first, then likeness), and on 10
    November `11:7:40:8:3`, which starts at about the model's own share.
  - Fizgig reports that starting at 11 stopped the hair darkening late in a run and gave higher late likeness. It
    tuned that schedule together with its Element boost (the face and hair counting 9x early in the run; RulZ AI
    Trainer has its own, off by default: [Element boost](#element-boost-experimental-off-by-default)).
  - It still offers `60:7:30:8:3` as slower to train but known to work well.
- **Unmeasured here**, but for one Krea 2 run of `60:7:30:8:3` that tied the plain run.
  - RulZ AI Trainer's default already starts at 50%, so race `clean_share: "60:7:30:8:3"` (or `"11:7:40:8:3"` with
    `optimizer: muon`) against `""` on your own data. It works with every model and timestep mode.
  - On MiniMax-H3-Image, whose steps train only at its 6 fixed levels, the share is the steps at its last level
    (0.232); the *H3 Image 40* button fills in Fizgig's `40`.

</details>

<details><summary>Flow matching loss and band loss</summary>

- **Flow matching loss.** `x_t = (1 - sigma) x0 + sigma * noise`, target `noise - x0`, timestep = `sigma * 1000`,
  sigmas snapped to the model's 1000-step training grid. Default sampling is logit-normal; `timestep_shift` is
  available.
- **Band loss** (`loss_type: band`, experimental, after AI-Toolkit; the default is `mse`). The error is split into
  fine-to-coarse detail bands (a Laplacian pyramid over the latent).
  - Each band is weighted by how much of it the noise left visible at that step: `snr_k / (1 + snr_k)`, where `snr_k`
    is the step's signal-to-noise ratio times the band's power in the clean latents over its power in the noise
    (measured on the batch).
  - Near sigma 0 every weight is 1, so it is plain MSE.
  - At high sigma the fine bands the noise has buried drop out instead of adding gradient noise; coarse shapes still
    train.
  - It never weighs more than MSE, so the loss value runs lower (most at high noise) and is not comparable with an
    MSE run's. Judge it by samples and probes.
  - Unmeasured here: race `loss_type: band` against `mse` (it is a race setting). It works with region weights,
    loss weighting and every model.
- **Signal correction noise** (`signal_correction_noise`, experimental, after AI-Toolkit's
  `do_signal_correction_noise`; since 5.21.0, default 0 = off, 0 to 1). A little of the clean latent is subtracted from
  the training noise: `noise - k x0`, with `k = scale (1 - sigma) / (1 - sigma + scale sigma)`. The noised input and the
  target both use it, so the model learns to push harder toward the picture.
  - `k` is 0 at pure noise, and the picture's share of the input never turns negative.
  - AI-Toolkit's default scale is 0.1. Its author warns that too high a scale can oversaturate or destabilise training.
  - It changes the target, so the loss is not comparable with a run without it. Judge it by samples and probes.
  - The clip's sound, LoRA Isolation's trigger-free pass, samples and probes keep plain noise.
  - Unmeasured here: race `signal_correction_noise: 0.1` against `0` (it is a race setting). It works with every model
    except Ostris MGIT, which trains without noise. On SDXL sigma is the flow noise level, not AI-Toolkit's
    timestep / 1000, so the fade differs a little from AI-Toolkit's.

</details>

<details><summary>LoRA blocks and samples</summary>

- **LoRA** goes on the DiT attention and FFN projections (`q, k, v, o, ffn_up_gate, ffn_down`) in all 42 blocks, or
  only the blocks you pick (`lora_blocks`, e.g. `21-41`, `10-31,40`, `even`; the UI has a per-block toggle grid with
  presets).
  - Blocks without LoRA get no backward pass if they sit before the first trained block, so training only later blocks
    is also faster per step.
  - The exported file simply omits the untrained blocks.
  - Optionally also the two text-projection blocks inside the DiT.
  - The Qwen text encoder stays frozen, as the authors recommend.
- **Samples** use MOSS-Image's turbo LoRA by default. The values here are the Classic ones (a new setup has Fizgig's:
  [Preview recipe](#preview-recipe-fizgig-or-classic-preview_recipe)): 12 steps, CFG 1, shift 5; on Base also Kijai's
  SFT sampling LoRA.
  - With *Turbo LoRA* set to none they use the Euler schedule at shift 5 with 25 steps and CFG 3.5 (community values
    for Base; 20 steps and CFG 3 before 3.54.0) and the negative-branch layer-22 skip (`sample_skip_layer`, 22; the
    wizard sets it to -1, see **MOSS-Image defaults** above).

</details>

## Using two GPUs

- **`multi_gpu: data_parallel`** speeds training up (roughly 1.7-2x throughput with two cards). Each GPU must fit the
  whole model.
- **`multi_gpu: model_split`** halves the memory per GPU but is not faster, since the GPUs take turns.

<details><summary>Data parallel in detail</summary>

- `multi_gpu: data_parallel` with `devices: cuda:0,cuda:1` loads a full model copy on each GPU; every step each copy
  trains its own images (effective batch = batch_size x GPUs), the LoRA gradients are averaged onto the primary, the
  optimizer steps once and the LoRA weights are broadcast back.
- The faster card waits for the slower one each step.
- It needs no torch.distributed and works on Windows.
- Each GPU must fit the whole model, so pair it with `transformer_quant: int8_convrot` or `nvfp4` on 16 GB cards, or
  bf16 at modest resolutions.

</details>

<details><summary>Model split in detail</summary>

- `multi_gpu: model_split` places consecutive block ranges on different GPUs instead.
- It halves the memory per GPU (full bf16 at high resolution becomes possible) but is not faster, since the GPUs take
  turns.
- The split is auto-balanced by estimated cost (blocks before the first trained block are forward-only and cheap;
  every later block also runs backward), or set `split_plan: "cuda:0=0-25;cuda:1=26-41"` to give the faster card more.

</details>

Measured on an RTX 5060 Ti + RTX 4060 Ti at 1 MP, seconds per step of 2 images (per image in brackets):

| model | eager | compiled |
|---|---|---|
| MOSS-Image, int8_convrot | 7.30 (3.65) | **4.79 (2.40)** |
| Krea 2, nvfp4 | 12.74 (6.37) | 11.81 (5.91) |

### Unequal GPUs (`dp_balance`)

Each step waits for the slowest GPU. `dp_balance: auto` (the default) times every GPU's batches during the first
steps, logs them, and when the GPUs differ splits a step's batches by speed.

- **`auto`:** the images per step and the random draws stay the same; only the waiting goes.
- **`grow`** lets the faster GPU run more batches in the slower one's time (for example 3+2), so a step holds more
  images and `steps` should be lowered to match.
- **`off`** keeps lockstep.

<details><summary>When it splits, and what was measured</summary>

- **Example:** with `gradient_accumulation: 4` on two cards that run 1 : 1.6, 5+3 instead of 4+4.
- A split replaces lockstep only when it is at least 5% faster per image; it is re-checked every 25 steps (another job
  may share a card), resets when a resolution step-up starts a new stage, and is kept in training states.
- With one batch per GPU per step there is nothing to split; that is when `dp_balance: grow` helps.
- Drawing all of a step's batches first also drops the sync points between micro-batches: Krea 2 with
  `gradient_accumulation: 4` trains at 6.26 s per image against 6.37 at 1 per step.
- **On these two cards** the balancer finds nothing to split. Alone, the 5060 Ti trains Krea 2 nvfp4 at 8.5 s per
  image (FP4 tensor cores) and the 4060 Ti at about 12.5 (it dequantizes), but together they measured 14.2 and 12.4 s
  per batch.
- **Why, most likely:** both GPUs are driven by threads of one Python process; the 5060 Ti's many short FP4 kernels
  most likely wait on the other thread's turn at the interpreter, while the 4060 Ti's longer kernels hide it.
- Compiling cuts the work the threads do in Python (see the table above).

</details>

### Splitting side jobs across the GPUs (`parallel_jobs`, on by default)

With either multi-GPU mode, the work around training is split across the GPUs too. Each GPU has its own worker
that pulls the next job from a shared queue, so the faster card simply does more of them:

- **Samples and probes**: every sample prompt and every probe render (face, body, each seed) is a job.
- **Latent caching**: a VAE copy per GPU, each encoding its share of the images (and their flips).
- **Text caching**: a second text encoder copy is loaded on the other GPU when that saves time.
- **SAM 3 region masks** (`region_weights` with `mediapipe+sam3`): a SAM 3 copy per GPU, each kept resident for the
  whole batch instead of moving to the GPU and back for every image.

Turn the switch off ("Split samples, probes and caching across GPUs") to keep all side jobs on the primary GPU.

<details><summary>Side jobs in detail</summary>

- **Samples and probes:** two probes means one per GPU. In data parallel each GPU renders on its own training copy.
- In model split the training model spans both GPUs, so images split only when a separate sampling model is set (it
  gets a copy per GPU). Scoring stays on the main thread after the renders.
- **Text caching** needs the encoder to sit wholly on one GPU (a quantized Qwen3.5-9B, about 10 GB), and timing has to
  show that the copy saves more than it costs to load. A bf16 encoder (19 GB) is spread over both GPUs and stays a
  single copy.
- **The timing:** the first three batches are timed on the loaded encoder, and a second copy is loaded only if it
  saves more time than loading it takes (about 13 s for the int8 Qwen3.5-9B).
- Face detection (InsightFace) and MediaPipe run on the CPU and are not split.
- With `compile_model`, the first sampling round of each image size runs one GPU after the other while the graphs
  compile; later rounds run in parallel.
- Images rendered on different GPU models differ very slightly in their pixels (different kernels); the same seed
  gives the same picture.

</details>

Measured with data parallel on an RTX 5060 Ti + RTX 4060 Ti (8 images, 512 px, 8 sampling steps):

| Side job | One GPU | Split across both |
|---|---|---|
| 2 samples | 28.6 s | 14.7 s |
| Face + body probe (render and score) | 35.4 s | 17.7 s |
| Latent cache, 8 images + flips | 5.6 s | 1.9 s |
| SAM 3 region masks, 8 images | 16 s (was 28 s before SAM 3 stayed resident) | 9 s |

With `multi_gpu: off` the second GPU can render the likeness probes while training goes on instead: see
[Probes on a second GPU](#probes-on-a-second-gpu-probe_async).

## Model sources and quantization

**Single safetensors files (the default, `model_source: files`)**: the model you pick comes as ComfyUI files from
Comfy-Org's repackages on Hugging Face, downloaded on the first run (into Hugging Face's cache, reused after that; the
WebUI's *Download now* fetches them ahead of time).

`model_file_quant` and `text_encoder_file_quant` pick the format, `int8_convrot` by default (about half of bf16, trains
as fast, under 1% error). Where a model has no such file, `model_file_quant` falls back to the family's own: fp8 for
FLUX.2 Klein 9B and Wan 2.2 A14B, bf16 for Klein 4B, Z-Image, Anima, Wan 2.2 TI2V-5B and LTX-2.3.

<details><summary>What the log shows during a download</summary>

While a run downloads, `train.log` gets a line per 2% of the bytes written, or every 15 seconds (since 3.19.1; before,
it showed 0% and then nothing until the file was there).

</details>

<details><summary>Which files each model uses, and their sizes</summary>

| Model | Repo | Diffusion model | Text encoder | VAE |
|---|---|---|---|---|
| MOSS-Image Base / SFT | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | int8_convrot 5.4 GB, bf16 10.2 GB | Qwen3.5-9B int8_convrot 9.8 GB, bf16 19.3 GB | `flux2-vae_small` |
| Krea 2 Raw / Turbo | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) | int8_convrot 13.5 GB, fp8_scaled 13.1 GB, bf16 26.3 GB | Qwen3-VL-4B int8_convrot 4.9 GB, fp8_scaled 5.2 GB, bf16 8.9 GB | `qwen_image_vae` |
| FIBO 2.0 dev / Edit Turbo | [Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0) | int8_convrot 8.4 GB, bf16 16.5 GB | Qwen3-VL-4B, the same files as Krea 2's | `flux2-vae` |
| Qwen-Image 2.1 / Turbo | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | int8_convrot 7.3 GB, bf16 14.2 GB | Qwen3-VL-8B int8_convrot 9.4 GB, bf16 17.5 GB | `qwen_image_2.1_vae_bf16` |
| FLUX.2 Klein 9B Base / distilled | BFL's [FLUX.2-klein-base-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8) and [-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) (gated); bf16 in FLUX.2-klein-base-9B and -9B | fp8 8.9 GB, bf16 16.9 GB (read up to bf16, then quantized for your GPU) | [Comfy-Org/Flux-2-Klein-9B](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B) Qwen3-8B fp8 mixed 8.1 GB, bf16 15.3 GB | `flux2-vae` |
| FLUX.2 Klein 4B Base / distilled | [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) (Apache 2.0, not gated) | bf16 7.75 GB (the only format; quantized for your GPU on load) | Qwen3-4B bf16 8.0 GB (its fp4 file is not read) | `flux2-vae` (the 9B's) |
| Z-Image Base / Turbo | [Comfy-Org/z_image](https://huggingface.co/Comfy-Org/z_image) (`z_image_bf16`) and [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) (`z_image_turbo_bf16`), also as `_int8_convrot` (both) and `_nvfp4` (Turbo only); Apache 2.0, not gated | bf16 12.3 GB (the default, quantized for your GPU on load), int8_convrot; nvfp4 for Turbo only | Qwen3-4B bf16 8 GB (`qwen_3_4b`, from Comfy-Org/z_image_turbo), or fp8_scaled (`qwen_3_4b_fp8_mixed`) | `ae` (the FLUX.1 VAE, not the FLUX.2 one) |
| Anima Base (and Turbo for previews) | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) (`split_files/`, CircleStone Labs Non-Commercial License, not gated); Anima 2.9B: [Gazingstars123/Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) | bf16 only: Base 3.99 GB (`anima-base-v1.0`), Turbo 3.99 GB (`anima-turbo-v1.2`, previews), 2.9B 5.57 GB (quantized for your GPU on load; fp8 files are refused) | Qwen3 0.6B bf16 1.14 GB (`qwen_3_06b_base`; it runs in fp32) | `qwen_image_vae` (the Krea 2 one) |
| Ostris MGIT (preview) | [ostris/ostris_mgit_preview](https://huggingface.co/ostris/ostris_mgit_preview) (Apache-2.0, not gated) | bf16 17 GB (the one file holds the blocks, the word table and the image tokenizer; quantized for your GPU on load) | inside the file (a Qwen3 word table, on the CPU) | inside the file |
| FLUX 3 Klein Base / distilled | [black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) (BFL's own, gated) | int8_convrot 5.8 GB, nvfp4 5.3 GB, bf16 11.1 GB (files; 5.1 / 4.8 / 9.7 GB loaded) | Qwen3-VL-4B int8_convrot 4.9 GB, bf16 8.9 GB | `flux2-vae` |
| Ideogram 4 | [Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4) | int8_convrot 9.6 GB, fp8_scaled 9.3 GB, nvfp4_mixed 5.5 GB (no bf16 release) | Qwen3-VL-8B: int8_convrot 9.4 GB and bf16 17.5 GB from Comfy-Org/Qwen-Image-2.1 (the same model), fp8_scaled 10.6 GB and nvfp4 6.3 GB from Comfy-Org/Ideogram-4 | `flux2-vae` |
| Ideogram 4.6 | [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (gated: accept the licence, token needed) | int8_convrot 9.59 GB, bf16 18.56 GB (no fp8 or nvfp4 file) | the same Qwen3-VL-8B as Ideogram 4 (int8_convrot 9.4 GB, bf16 17.5 GB, Comfy-Org/Qwen-Image-2.1) | `flux2-vae` from Comfy-Org/Ideogram-4 (ungated) |
| MiniMax H3 FL2VA / Ref2VA | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | pruned_int8_convrot 21.0 GB, pruned_bf16 40.2 GB, int8_convrot 34.0 GB, bf16 66.3 GB | Qwen3-VL-32B (50 layers) int8_convrot 27.1 GB, nvfp4_awq 15.7 GB, bf16 51.5 GB (the 15.7 GB w4a8 file reads when you set it yourself) | `minimax_h3_video_vae_fp16` (5.2 GB) + `minimax_h3_audio_vae_fp32` (0.6 GB) |
| P-H3-Image | [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy) | int8_convrot 21.2 GB, bf16 40.5 GB (both pruned; the w4a8 file reads when you set it yourself) | Qwen3-VL-4B + text connector int8_convrot 5.1 GB, bf16 9.1 GB | `p-h3-image_vae_bf16` (5.6 GB) |
| MiniMax-H3-Image | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | int8_convrot 21.0 GB, bf16 40.2 GB, w4a8 12.5 GB (all pruned; w4a8 holds int8 weights once read) | MiniMax H3's Qwen3-VL-32B files, from Comfy-Org/MiniMax-H3 (the same bytes) | `minimax_h3_image_vae_fp16` (1.2 GB) |
| PAN 2 | none published: make them once from [IFM/PAN2](https://huggingface.co/IFM/PAN2) with `scripts/pan2/convert_pan2.py` and set all three file fields | see [PAN 2](#pan-2) | Qwen3.5-9B (30 of its 32 layers), from the same converter | Wan 2.2 VAE, from the same converter |
| Wan 2.2 TI2V-5B | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) (Apache-2.0, not gated) | fp16 10.0 GB (`wan2.2_ti2v_5B_fp16`, quantized for your GPU on load) | UMT5-XXL fp16 11.4 GB (`umt5_xxl_fp16`), fp8_scaled 6.7 GB (`umt5_xxl_fp8_e4m3fn_scaled`), int8_convrot 5.7 GB (`umt5_xxl_int8_convrot`) | `wan2.2_vae` (1.4 GB; shared with PAN 2) |
| Wan 2.2 T2V-A14B / I2V-A14B | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) (Apache-2.0, not gated) | two 14B experts (`wan2.2_{t2v|i2v}_{high|low}_noise_14B_fp8_scaled` 14.3 GB each, or `_fp16` 28.6 GB each; `transformer_file` = high, `transformer_file_2` = low; quantized on load) | UMT5-XXL as for the 5B | `wan_2.1_vae` (254 MB; the Wan 2.1 VAE, NOT the 5B's) |
| LTX-2.3 | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) / [Lightricks/LTX-2.3-fp8](https://huggingface.co/Lightricks/LTX-2.3-fp8) + [Comfy-Org/ltx-2](https://huggingface.co/Comfy-Org/ltx-2) (LTX-2 Community License) | bf16 all-in-one 46.1 GB (`ltx-2.3-22b-dev`), fp8 all-in-one 29.1 GB (`ltx-2.3-22b-dev-fp8`), quantized on load; nvfp4 file refused | Gemma 3 12B from `Comfy-Org/ltx-2`: fp8_scaled 13.2 GB (default), bf16 24.4 GB, fp4_mixed 9.4 GB (tokenizer inside) | video VAE, audio VAE and vocoder are inside the all-in-one model file |
| LTX-2.5 | none for single files: use Hugging Face (`model_source: hf`, [Lightricks/LTX-2.5-Diffusers](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), gated, LTX-2.x Community License) | `transformer_full/` (~38 GB bf16, quantized on load); split ComfyUI and single files not supported yet | Gemma 4 Unified (~24 GB, `transformers` 5.14.1+, runs only while caching) | `vae/`, `audio_vae/`, `vocoder/` and `connectors/` from the same repo |
| SDXL (and fine-tunes) | nothing from Comfy-Org: with `transformer_file` empty, `sd_xl_base_1.0_0.9vae.safetensors` from [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) is downloaded. Or set `transformer_file` to one all-in-one `.safetensors` checkpoint (for example `sd_xl_base_1.0.safetensors`), or use the Hugging Face source | the checkpoint's UNet (about 5 GB in bf16; `transformer_quant` int8 / int8_convrot quantizes its transformer blocks while loading, about 3 GB) | both CLIP text encoders (CLIP-L and OpenCLIP bigG, about 1.6 GB), read from the checkpoint unless `text_encoder_file` is set | the checkpoint's VAE, kept in fp32, unless `vae_file` is set |

</details>

To use files you already have, set `transformer_file`, `text_encoder_file` and `vae_file` (the WebUI's optional file
fields): only the ones left empty are downloaded. Fused-qkv ("repacked") files are split back automatically.

The tokenizer is downloaded once (a few MB) if not given.

<details><summary>MOSS-Image: its own tokenizer and VAE</summary>

- MOSS-Image only takes its own Qwen3.5 tokenizer. Earlier versions took the first tokenizer folder under `models/`,
  Krea 2's when one was there, which turned every MOSS-Image prompt into the wrong tokens (noise in samples and in the
  cached training captions); those cached captions are encoded again automatically.
- For decoding MOSS-Image samples use the VAE that matches MOSS-Image (the FLUX.2 klein "small" VAE,
  `flux2-vae_small.safetensors`); the encoder is identical across Flux2 VAEs, so caching latents works with either.

</details>

**Hugging Face / diffusers folder** (`model_source: hf`): the original diffusers repos (pick Base or SFT, or any
local folder with `transformer/`, `text_encoder/`, `tokenizer/`, `vae/`), downloaded into `models/`.

**Base model from a link** (`transformer_link`): instead of a local diffusion model file (for SDXL: the all-in-one
checkpoint), give a link to its `.safetensors` file on Civitai or Hugging Face.

<details><summary>What the run does with a link, which links work, tokens</summary>

- The run downloads it when it starts, into `models/linked/<sha256[:12]>/<name>` (resumable, its size and sha256
  checked; busy servers and dropped connections are retried), and trains on that file.
- A link pinned to one file (a Civitai version, a Hugging Face commit) whose download is finished starts without the
  network (`models/linked/links.json` remembers it).
- A link without a version means the latest and is checked at every start.
- The run's job folder says which file it was (`model_link.json`: the pinned link and its sha256; its `config.yaml`
  names the downloaded file).

- Accepted links: `https://civitai.com/models/<id>[/<name>][?modelVersionId=<version>]` (no version: the model's
  newest), `https://civitai.com/api/download/models/<version>[?fileId=<file>]`, `civitai:<version>` (civitai.green
  too); `https://huggingface.co/<owner>/<repo>/resolve/<revision>/<file>.safetensors` (or its `blob` link) and
  `hf://<owner>/<repo>[@revision]/<file>.safetensors` (model repositories only).
- Only the diffusion model: not the text encoder, VAE or Wan 2.2's second expert. Not together with `transformer_file`,
  only with `model_source: files`, and the model family must be picked (`model_arch`, or a model path that names it):
  the link alone does not say which model it is.
  - Wan 2.2 A14B (two expert files) cannot take a link.
  - A Civitai model must be a Checkpoint (a LoRA is refused, with what it is), and a file of a family this trainer does
    not train (SD 1.5, Flux.1, ...) or of another family than the run's is refused before anything downloads.
- Tokens stay on this PC.
  - Hugging Face: `HF_TOKEN`, else your saved Hugging Face login (gated repos: accept the licence on the model's page
    first).
  - Civitai: `CIVITAI_TOKEN`, else the token saved on this PC (`~/.rulztrainer/civitai_token.json`, readable by you
    only); public files need none.
  - A `token=` pasted into a link is dropped, never kept.
  - Send to vast.ai never gives the instance a token: this PC asks for a short-lived signed download address and the
    instance downloads the file itself (docs/vast-send-contract.md, section 12).
  - A run queued on an instance some other way downloads the link there without a token, so only a public file works
    that way.

</details>

<details><summary>FIBO 2.0 single files</summary>

ComfyUI's single files name and fuse some layers in their own way. They are converted on load, as follows for three
models.

**FIBO 2.0 from single files**: ComfyUI's FIBO file fuses `to_q/to_k/to_v` into `qkv`, the cross-attention and Perceiver
`to_k/to_v` into `to_kv` and the feed-forward `w1/w3` into `w13`, and zero-pads the feed-forward width from 9536 to
9728.

- On load the fused weights are split back (an int8 weight is cut by rows with its per-row scales) and the padding is
  cut off, so the model, and every LoRA trained on it, has Bria's shapes: a LoRA trained from single files loads in
  diffusers.
- The int8 `w2` loses its padding columns by being dequantized, cut and quantized again (its Hadamard rotation groups do
  not survive the cut), as per-row int8.
- Checked against Bria's weights: every split part and every cut, re-quantized weight matches at cosine 1.00, and every
  diffusers weight is present.
- The text encoder is Krea 2's Qwen3-VL-4B file (byte-identical in both repos) run text-only, the VAE MOSS-Image's Flux2
  loader.

</details>

<details><summary>Krea 2 single files</summary>

**Krea 2 from single files** works the same way with ComfyUI's Krea 2 files.

- The diffusion model: ComfyUI's own `blocks.N.attn.wq` layout is renamed to ours on load.
- `transformer_quant: auto` keeps a quantized file's format where it fits, converts an int8 file to nvfp4 on a single 16
  GB card, and quantizes a bf16 / fp8 file for the memory it runs in.
- A file name containing "turbo" marks the distilled model, whose sampler shift is fixed.
- The Qwen3-VL-4B text encoder: ComfyUI's or the HF layout; the vision tower is dropped and the language model runs
  text-only, which gives the same features.
- The Qwen-Image VAE: its original Wan layout is converted with diffusers' converter; the latent statistics are built
  in.
- The Qwen3-VL tokenizer comes from a downloaded Krea 2 repo if there is one, else `Qwen/Qwen3-VL-4B-Instruct` (not
  gated, a few MB).
- The family is read from the diffusion-model file's header, so the file name does not matter.
- Checked against the Hugging Face model: the VAE file matches exactly, the int8 and scaled-fp8 text encoder files match
  the bf16 encoder at cosine 0.999 (quantization noise), and ComfyUI's int8_convrot DiT file matches the HF weights
  quantized the same way.

</details>

<details><summary>FLUX 3 Klein single files</summary>

**FLUX 3 Klein from single files**: BFL's files keep their own module names, which the port uses too; the int8 ConvRot
files fuse each block's q / k / v into `qkv`, split back by rows on load.

- The reference-image (editing) mode is not loaded (about 0.7 GB of an int8 file, 1.3 GB of a bf16 one), hence the
  smaller loaded sizes in the table.
- BFL's nvfp4 file keeps about a quarter of its block weights in bf16 (4.8 GB loaded); `transformer_quant: nvfp4` on any
  Klein file quantizes them all (3.0 GB). See [FLUX 3 Klein](#flux-3-klein).

</details>

Accepted weight formats:

- bf16 / fp16 / fp32, fp8 (upcast) and ComfyUI's scaled fp8 (`weight_scale` applied on load)
- ComfyUI `int8_tensorwise` with or without ConvRot (Hadamard rotation)
- ComfyUI's grouped `w4a8` / `w6a8` int files (read as the int8 ConvRot weights they decode to, so they save download
  size, not memory; text encoder files too since 5.39.0)
- ComfyUI `nvfp4`.

The int8 and nvfp4 formats are decoded exactly as comfy_kitchen does (verified against the HF weights: re-quantizing
them with RulZ AI Trainer reproduces the ComfyUI file bit for bit).

*Diffusion model quant* / *Text encoder quant*:

| value | effect |
|---|---|
| `auto` | keep a quantized file's format (int8/nvfp4 files stay quantized). A bf16 file stays bf16 on MOSS-Image, PAN 2 and SDXL; FIBO 2.0, Krea 2, Qwen-Image 2.1, the Kleins, Ideogram 4 and 4.6, Z-Image, Anima, the MiniMax H3 models, Wan 2.2, LTX and Ostris MGIT quantize it to fit your GPU's memory (see each model's section) |
| `none` | dequantize everything to bf16 |
| `int8`, `int8_convrot` | quantize eligible Linear layers on load (about half the VRAM) |
| `nvfp4` | quantize on load to FP4 with FP8 block scales (about a quarter of the VRAM) |

Only the frozen base weights are quantized. The LoRA trains in fp32. Exported LoRAs are bf16 by default
(`lora_save_dtype`).

Quantizing on load works on row chunks of each weight (about 16M weights a chunk for int8, 4M for nvfp4), so its fp32
temporaries stay small.

<details><summary>Memory used while quantizing, measured</summary>

- For a 16384 x 6144 Krea 2 feed-forward weight in bf16, the CPU peak above the loaded weight (the quantized result
  included) dropped from 1.15 GB to 0.27 GB for int8 / int8_convrot and from 2.3 GB to 0.18 GB for nvfp4.
- On the CPU the bytes are the same as quantizing the whole weight at once.
- GPU peaks were not measured, and neither was whether the GPU rounds the int8_convrot rotation the same at every chunk
  size.

</details>

### int8 compute: W8A8 (`int8_matmul`, `int8_backward`, `fused_lora`)

int8 and int8_convrot layers do not dequantize their weight any more. With `int8_matmul: true` (the default) each Linear
runs **W8A8**: the activations are quantized per token to int8 (symmetric, fp32 scale per row), the int8 activations are
multiplied with the stored int8 weight by `torch._int_mm` (int32 accumulate), and the result is rescaled by the
activation scale and the per-output-row weight scale in the compute dtype.

<details><summary>How W8A8 works</summary>

- For int8_convrot files the activations are first rotated with the same grouped Hadamard (group 256) the weight was
  stored with: x W^T = (xH)(WH)^T, so no inverse rotation of the weight is needed.
- This rotation spreads activation outliers over the group, which is what makes per-token int8 accurate on these models.

- The two elementwise passes around the GEMM (per-token quantization of the activations, int32 -> bf16 rescale by both
  scales) are single fused triton kernels when `triton` imports (`triton-windows` on Windows, in `requirements.txt`;
  triton ships with the Linux torch wheels).
- For int8_convrot the Hadamard rotation of the activations is folded into the quantization kernel: H_256 = H_16 (x)
  H_16.
- Each 256-group of a token row is rotated as H_16 X H_16 with two tiny tensor-core dots (fp32 accumulate, the
  intermediate carried as a bf16 hi + lo pair).
- The row amax is taken over the rotated values and they are quantized straight from registers; the rotated bf16 tensor
  is never written.
- Without triton the eager PyTorch versions run (a bf16 matmul for the rotation, then two and three memory passes); the
  choice is made once at import and a kernel failure at run time logs one warning and switches to eager.
- `RULZ_W8A8_TRITON=0` forces the eager path, e.g. for the before/after bench.

</details>

<details><summary>Measured speed: int8 against bf16</summary>

The previous behaviour (`int8_matmul: false`) dequantized the weight to bf16 in every forward *and* every backward,
three times per step with gradient checkpointing, which made int8 training about 3x slower than bf16.

Measured with `scripts/bench_int8.py` (4096 tokens, int8_convrot, 50 iterations; "eager" is the same W8A8 path with
`RULZ_W8A8_TRITON=0`), forward / forward+backward ms:

| layer (K -> N) | path | RTX 5060 Ti | RTX 4060 Ti |
|---|---|---|---|
| 3072 -> 8192 (ffn up) | bf16 weight | 4.1 / 8.3 | 4.8 / 8.9 |
| | W8A8 fused, bf16 backward (the default before 4.33.0) | **1.9** / 6.7 | **2.3** / 7.2 |
| | W8A8 fused, int8 backward | 1.9 / 4.7 | 2.3 / 5.6 |
| | W8A8 fused, Hadamard as a separate matmul (previous) | 2.0 / 6.7 | 2.4 / 7.3 |
| | W8A8 eager, bf16 backward | 2.9 / 7.5 | 3.5 / 8.3 |
| | W8A8 eager, int8 backward | 2.9 / 6.6 | 3.5 / 8.2 |
| | dequantize per call (old) | 6.5 / 12.9 | 7.3 / 14.6 |
| | `torch._int_mm` alone | 1.2 | 1.3 |
| 8192 -> 3072 (ffn down) | bf16 weight | 4.2 / 8.3 | 4.7 / 8.9 |
| | W8A8 fused, bf16 backward | **1.7** / 6.5 | **2.0** / 7.2 |
| | W8A8 fused, int8 backward | 1.7 / 4.6 | 2.0 / 5.5 |
| | W8A8 fused, Hadamard as a separate matmul (previous) | 2.1 / 7.1 | 2.5 / 7.7 |
| | W8A8 eager, bf16 backward | 3.2 / 8.3 | 4.0 / 9.2 |
| | dequantize per call (old) | 6.4 / 12.9 | 7.3 / 14.6 |
| 3072 -> 3072 (q/k/v/o) | bf16 weight | 1.5 / 3.1 | 1.8 / 3.3 |
| | W8A8 fused, bf16 backward | **0.8** / 2.6 | **1.0** / 3.0 |
| | W8A8 fused, int8 backward | 0.8 / 2.0 | 1.0 / 2.6 |
| | W8A8 fused, Hadamard as a separate matmul (previous) | 0.9 / 2.8 | 1.1 / 3.1 |
| | W8A8 eager, bf16 backward | 1.5 / 3.3 | 1.9 / 3.8 |
| | dequantize per call (old) | 2.4 / 4.8 | 2.7 / 5.5 |

- With the fused kernels the forward is 2-2.4x faster than bf16 on every MOSS layer shape (the eager W8A8 path was 1.4x
  on the ffn layers and only bf16 speed on the 3072 -> 3072 ones).
- Folding the Hadamard into the quantization kernel took the rotate + quantize step from 0.31 / 0.93 ms (K = 3072 /
  8192, 4060 Ti) to 0.13 / 0.44 ms; the remaining gap to the bare int8 GEMM is the int32 -> bf16 rescale of the output
  plus that one read of x.
- With checkpointing the forward runs twice per step, so a step is bf16 speed or better at half the VRAM.
- Forward error versus the dequantized weight is under 1% (the activation quantization), the same order as the weight
  quantization itself.
- The fused quantizer and rescale round exactly like the eager ones (the rescale even avoids the eager path's second
  bf16 rounding); the fused rotation keeps the rotated values in fp32 where the separate bf16 matmul rounds them.
- Its int8 values are within 1 LSB of the two-step path and closer to the exact rotation (about 5% of the two-step
  values are 1 LSB off an fp64 reference, about 0.002% of the fused ones).

</details>

`int8_backward` chooses how grad_x is computed:

| value | effect |
|---|---|
| `int8` (default since 4.33.0) | the weight scale is folded into grad_out, grad_out is quantized per token to int8 and multiplied with the int8 weight; about 1% gradient error, saves the bf16 weight copy; 13-18% less step time on an RTX 5090 (Krea 2, 1 MP) |
| `bf16` | exact: the int8 weight is widened to bf16 once per backward and grad_x = grad_out @ W (no activation or gradient quantization; convrot applies the inverse Hadamard to grad_x) |

<details><summary>Why <code>int8</code> became the default (4.33.0)</summary>

A 9-run Krea 2 character race (rank 64 Keel, 1500 steps, two seeds per arm and a twin) scored the int8 backward above
the bf16 one on both seeds (combined likeness 62.3 vs 51.1 averaged over the last five probes) and ran 13% faster.

- The seed-to-seed noise (11 points, mostly the body score) was larger than the gap that would matter, so this shows no
  loss, not a proven gain.

</details>

Configs that set `int8_backward` keep it; set `bf16` for the exact backward.

The error stays at about 1% however small the gradients are. It used to grow for a token whose largest gradient (with the
weight scale folded in) was under 1e-12, and under 4e-15 the token's gradient was lost. Picture runs were about 1000 times
above that, long clips with gradient accumulation closer to it. Checked on the CPU, not on a GPU.

<details><summary>When int8 layers fall back to another path</summary>

- CPU tensors and shapes the int8 kernel rejects (in/out features not multiples of 8) use the dequantize path silently.
- A kernel error at run time logs one warning and falls back for that call.
- Rows are padded to 17 when a call has 16 tokens or fewer, because `torch._int_mm` refuses smaller M.

</details>

In the WebUI the two settings are *int8 layers compute* and *int8 backward* in the model section.

<details><summary>The fused backward kernel (since 4.9.0)</summary>

Since 4.9.0 the `int8` backward's matmul and rescale are one fused triton kernel, which reads the stored int8 weight as
it is (no transposed copy per call).

- Its output is bit-identical to the `torch._int_mm` path.
- Measured on an RTX 5090 (Krea 2 layer shapes at 1 and 2 MP): 17.2 -> 13.8 ms for that part of the backward.
- In a Krea 2 Raw int8_convrot run at 1 MP with every block checkpointed, a step went from 1.42 to 1.34 s (-5.6%) and
  the peak memory from 16.61 to 16.38 GB, with the same loss.
- In that run the `int8` backward was already faster than `bf16` (1.59 s per step).
- Against the then default (`bf16` backward, auto kept blocks), on another RTX 5090 with the same model, rank 32 and
  adamw8bit at 1 MP: 1.389 -> 1.141 s per step (-18%), the loss within run-to-run noise over 60 steps; the 2026-12-02
  likeness race (see the box above) made `int8` the default in 4.33.0.
- The same kernel for the exact `bf16` backward was measured too and not used: it was 14% slower than cuBLAS, and
  widening the weight takes only about 5% of that backward.
- `RULZ_INT8_GRAD_TRITON=0` turns the fused kernel off; if it fails at run time, one warning is logged and the
  `torch._int_mm` path is used for the rest of the run.

</details>

<details><summary>A transposed weight copy for RTX 30 and 40 (<code>RULZ_INT8_GRAD_KMAJOR</code>)</summary>

The fused kernel can also read a transposed copy of the weight (`RULZ_INT8_GRAD_KMAJOR`, `auto` by default).

**Why.** The backward sums over the weight's out features, but the stored weight is contiguous along its in features, so
the int8 tensor cores get that operand in the wrong order. RTX 30 and 40 cards (compute capability 8.x) have no 8-bit
transposing load, so the kernel reads it one byte at a time.

Compiled ahead of time for sm_89 (sm_86 is the same), one main-loop iteration of the first tile config (128 x 128 x 64)
has 67 such byte loads and 455 instructions on the stored weight, and 3 and 365 on the copy; on the 128 x 128 x 128
tile, 131 -> 3 and 666 -> 426.

OneTrainer measured the stored order about 30% slower on an RTX 4070 Ti SUPER and transposes from 1536 tokens.

**What `auto` does.** On compute capability 8.x and from 1536 rows per call (tokens times batch), each backward call
first copies the weight with a tiled triton transpose and runs the kernel on the copy. The copy takes in x out bytes
(about 100 MB for Krea 2's widest layer) and is freed when the call returns. torch's own `.t().contiguous()` was not
used: it reads one byte per weight row in each warp.

The output is bit-identical either way, because int32 sums are exact. This was checked on the CPU with triton's
interpreter, for every tile config in both orders and for bf16, fp16 and fp32.

**The other values.** Hopper and Blackwell keep the stored order. `1` copies on any GPU at any token count; `0` never
copies. If the copy fails, one warning is logged and the stored order is used for the rest of the run; the fused kernel
stays on. An out-of-memory error is passed on as usual.

**Not measured on a GPU yet**: the 1536 threshold is OneTrainer's Ada figure.
`scripts/bench_i8_grad.py --skip-int8 --skip-fp4` times both orders per Krea 2 shape and token count, copy included, and
prints the token count from which the copy pays.

The sm_120 (RTX 50) build shows the same byte loads (67 per iteration; 237 instructions vs 93 on the copy), so that A/B
is worth running on an RTX 5090 too.

</details>

<details><summary>Triton's prefetch pass on RTX 30 and 40 (<code>RULZ_TRITON_PREFETCH</code>)</summary>

On RTX 30 and RTX 40 (sm_8x), triton 3.8 and newer add a prefetch pass to GEMM loops that keeps the next step's 8-bit
tiles in registers, one byte per register.

- The trainer compiles the `int8` backward kernel without that pass (only that kernel, only on triton 3.8+), as
  OneTrainer does for its own 8-bit matmul.
- This was checked by compiling, not on a GPU.
- With triton 3.9 for sm_86 and sm_89, 4 of the kernel's 8 autotune configs spilled registers with the pass (108 to 520
  bytes of spill stores per thread) and every config used more registers (230 to 255); without it none spill (128 to 255
  registers), which is the same code triton 3.7 made.
- On the k-major copy (see the box above) the same 4 configs spill with the pass (188 to 696 bytes) and none without it.
- RTX 50 is not affected: triton does not run the pass there. The output is the same either way; the speed has not been
  measured yet.
- `scripts/check_triton_prefetch.py` repeats the compile check without a GPU, and
  `scripts/bench_i8_grad.py --prefetch-ab` times both on an RTX 30 / 40.
- `RULZ_TRITON_PREFETCH=1` keeps the pass. The setting is part of the kernel's cache key, so a kernel cached the other
  way is not reused.

</details>

**Fused LoRA (`fused_lora`, opt-in, off by default).** A plain LoRA on a W8A8 layer otherwise runs as its own matmuls
next to the int8 ones, and each [tokens, features] result is written, read back and added.

With `fused_lora: true` the layer and its LoRA run as one autograd function (after OneTrainer's
`LinearW8A8LoRAFunction`).

<details><summary>How the fusion works, and when a kernel fails</summary>

- In the forward, the LoRA's up projection `scale * (x A^T) B^T` is added inside the int8 rescale kernel (fp32, one
  rounding with the bias).
- In the backward, the LoRA's input gradient `(g B) A` is added in the epilogue of the `int8` backward's grad_x kernel
  (with the weight in either order, see the boxes above), and with the `bf16` backward as one addmm onto grad_x.
- For int8_convrot it is added before the inverse Hadamard as `(g B)(A H)`: H is symmetric and orthonormal, so this
  equals adding `(g B) A` after it, and rotating the [rank, in] weight costs nothing next to another pass over grad_x.
- The LoRA still reads the unrotated x.
- With `lora_dropout` the forward is fused the same way and the LoRA's input gradient goes back through the dropout (its
  mask is autograd's, so a checkpoint's recomputation draws the same one).
- The result is the unfused one up to rounding (one rounding instead of two or three; the CPU tests see at most about 1
  bf16 / fp16 step of the largest value).

</details>

It applies only to `network_type: lora` without DoRA, on int8 / int8_convrot layers with `int8_matmul` on, bf16 or fp16
inputs on CUDA; everything else (LoKr, OFT, DoRA, nvfp4 or bf16 layers, a fine-tune, the sampling-only extras, Hull's
gains and Keel's face tap while armed) runs the plain path, and the log says when the setting does nothing.

It is a race key. `RULZ_FUSED_LORA_TRITON=0` turns its kernels off (the same sums then run as torch matmuls); if one
fails at run time, one warning is logged and the torch version is used for the rest of the run.

Untested on a GPU so far: `scripts/bench_int8.py --fused-lora` compares fused and unfused at Krea 2's layer shapes
(ranks 16, 32 and 64). In the WebUI it is *Fused LoRA*, next to *int8 backward*.

### nvfp4 compute: native FP4 on Blackwell (`nvfp4_matmul`)

nvfp4 layers multiply on the **FP4 tensor cores** of Blackwell GPUs (RTX 50, compute capability 12.x; B200 10.x) with
`nvfp4_matmul: true` (the default). The activations are quantized to NVFP4, and `torch._scaled_mm` multiplies them with
the stored NVFP4 weight. That is **W4A4**: faster than any other path, but the activations lose precision too.

By default the backward stays exact against the stored weight (dequantized to bf16 for grad_x); an opt-in FP4 backward
is described below.

<details><summary>How the activations are quantized</summary>

- A fused triton kernel does the quantizing: per 16-value block an e4m3 scale written straight into cuBLAS's swizzled
  layout, values rounded to e2m1 nearest-even, two per byte, plus a per-tensor fp32 scale.

</details>

GPUs without FP4 tensor cores (RTX 40 and older), `nvfp4_matmul: false`, CPU tensors and K not a multiple of 32
dequantize instead, now with one fused triton kernel (codes and scales read once, bf16 written directly; bit-identical
to the previous eager lookup).

On a mixed machine CUDA numbers the GPUs by speed, not by slot, so check which index is the RTX 50 card: the training
log lists the GPUs that run native FP4 and names a capable GPU that was not picked.

<details><summary>Measured speed of native FP4</summary>

Measured on an RTX 5060 Ti, one Krea 2 feed-forward layer (6144 -> 16384) on 4113 tokens:

| path | forward | error vs exact (random weights, uneven activations) |
|---|---|---|
| eager dequantize (previous) | 29.8 ms | 9.5% |
| fused dequantize | 17.2 ms | 9.5% (identical) |
| **native FP4 (W4A4)** | **4.0 ms** | 13.4% |
| bf16 weight, for reference | 16.7 ms | 0 |

The exact backward of that layer takes 17.5 ms either way. The kernels are checked bit for bit against the
reference quantizer and dequantizer in `tests/test_quant.py` (the native-matmul test runs on a Blackwell GPU only).

Whole training steps, Krea 2 LoRA (rank 16) in nvfp4 at 1 MP on one RTX 5060 Ti, batch 1, gradient checkpointing,
20 steps on the same 8 images:

| path | s/step | loss (average over 20 steps) |
|---|---|---|
| eager dequantize (previous) | 16.7 | 0.0714 |
| fused dequantize | 12.5 | 0.0713 |
| **native FP4** | **9.2** | 0.0724 |

Attention, norms and the bf16 backward are the same in all three, so the step gains less than the matmul alone.
Samples rendered through the native path come out clean.

</details>

**FP4 backward (`nvfp4_backward: fp4`, opt-in).** With native FP4 on, grad_x = grad_out @ W can run on the FP4 tensor
cores too.

<details><summary>How grad_out and the weight are quantized</summary>

- grad_out is quantized to NVFP4 in 16-value blocks along the output axis with stochastic rounding (unbiased; its block
  scales round up, so no value clips or flushes to zero).
- The weight is requantized along the other axis on the fly (a stored copy would cost 6 GB for Krea 2).

</details>

Only the gradient flowing back through the frozen base weights changes; the LoRA's own gradients stay in full precision.
The default stays `bf16` (exact).

<details><summary>Measured speed and error of the FP4 backward</summary>

Measured on the RTX 5060 Ti, Krea 2 layer shapes on 4113 tokens:

| layer | exact backward | FP4 backward | grad_x error vs exact |
|---|---|---|---|
| feed-forward up (6144 -> 16384) | 17.6 ms | 11.4 ms | 17.6% (cosine 0.985) |
| feed-forward down (16384 -> 6144) | 17.3 ms | 9.8 ms | 17.5% |
| attention q (6144 -> 6144) | 6.5 ms | 4.6 ms | 17.5% |

On the whole model (one fixed batch, all LoRA gradients at once) the FP4 gradients point the same way as the exact
ones with cosine 0.99 at sigma 0.2, 0.93-0.96 at 0.5 and 0.97-0.98 at 0.8, and are 1-5% shorter. A 20-step run
(same setup as above, back to back):

| backward | s/step (steps 5-20) | loss (average over 20 steps) | peak memory |
|---|---|---|---|
| bf16 (exact) | 8.73 | 0.0724 | 12.9 GB |
| **FP4** | **7.93** (-9%) | 0.0724 (every step within 0.0007) | 13.1 GB |

</details>

20 steps show that training behaves the same, not what thousands of steps do with noisier gradients. Compare
samples on your own data before using it for a final run, or race it: `int8_backward`, `nvfp4_backward` and
`fused_lora` are race keys, so one race row with `nvfp4_backward=fp4` beside the bf16 run (and a bf16 row with its
own `seed=` for the seed spread) shows whether FP4 keeps the likeness.

<details><summary>How the requantized weight is made, and where the error comes from</summary>

**Requantized weight from the stored codes (fp4 backward).** The weight the fp4 backward multiplies with, W^T in
16-blocks along the output axis, is made by one fused triton kernel straight from the stored FP4 codes and block scales:
each tile is decoded, rounded to the gradient's dtype, transposed in registers and requantized to nearest.

- Before, every backward dequantized the whole weight to bf16, copied it transposed, reduced its largest value over the
  whole tensor and then quantized it (on an RTX 5090, Krea 2 at 1 MP: about 0.15-0.2 s of a 1.19 s step).
- W^T's per-tensor scale depends on the weight alone, so it is reduced once per layer and kept (a few bytes; made again
  when the layer's tensors change, as with block swap, which copies them in every step).
- The result is meant to be bit-identical to the previous path: the maths are checked against it on the CPU
  (tests/test_quant.py); the kernel itself has not yet run on a GPU.
- `RULZ_NVFP4_WT_TRITON=0` turns just this kernel off; a kernel failure falls back to the previous path by itself.
- `scripts/bench_i8_grad.py` times it against the previous path on a GPU and checks every result bit for bit (it also
  sweeps tile configurations for the int8 backward GEMM).

Where the fp4 backward's grad_x error comes from (`scripts/fp4_backward_error.py`, CPU, synthetic Student-t weights
quantized to NVFP4 and synthetic gradients, Krea 2 layer shapes, 4096 tokens):

- grad_out's stochastic FP4 rounding alone gives 14.9-15.5%
- W^T's requantization alone 9.0%
- Both together 17.3-17.9%, close to the root of the summed squares (the two are independent).
- Exact W^T would leave about 15%.

</details>

**Keep the requantized weights (`nvfp4_backward_cache`, opt-in, off by default).** With `nvfp4_backward: fp4`, it keeps
each nvfp4 layer's requantized W^T on the GPU instead of making it again in every backward: about another half byte per
weight (Krea 2's 12.2 billion block weights: about 6.8 GB).

Not measured on a GPU yet: what it saves per step is open.

<details><summary>When the copies are built and let go, and what refuses them</summary>

- The copies are built before the kept-block memory is measured (`checkpoint_keep_blocks: -1`), so the measurement
  counts them, and only for blocks a backward runs through (from the first trained block on).
- If they do not fit, or a later step runs out of GPU memory, they are let go first (before fewer blocks keep their
  activations; the WebUI's out-of-memory restart also turns the option off first) and the run goes on without them.
- With `nvfp4_backward: bf16` the setting does nothing (in a race it applies to the fp4 rows only).
- A fine-tune (it trains the base weights) and block swap (the copies would stay on the GPU) refuse the setting.
- For a Wan 2.2 A14B expert pair it is switched off with a warning.

</details>

**Stabilizer and fused LoRA (`nvfp4_stabilizer_rank`, `nvfp4_fused_lora`, experimental, both off by default).** After
FourTune (arXiv 2607.05711). Neither has run on a GPU here; the speed figures below are the paper's.

<details><summary>The two settings in detail</summary>

- `nvfp4_stabilizer_rank: r` (0 = off, 16 to 64 typical) keeps each nvfp4 layer's top-r SVD part in bf16 beside the
  4-bit residual, so the outliers leave the 4-bit part and the FP4 matmuls and the fp4 backward round less. It only
  applies when the model is quantized to nvfp4 on load, not for an already-nvfp4 file. It adds r x (in + out) x 2
  bytes per layer and one SVD per layer at load.
- `nvfp4_fused_lora: true` runs a plain LoRA's (and the stabilizer's) projections inside the FP4 path, with a custom
  FP4 matmul whose output adds them before storing. The paper measured steps 2.27x faster than bf16 LoRA on an RTX
  5090, 1.82x of it from the LoRA fusion. Blackwell (RTX 50 / B200) only and plain LoRA only (not DoRA, LoKr, OFT);
  elsewhere the normal path runs.
- Like `nvfp4_backward_cache` they only matter with nvfp4 weights and `nvfp4_matmul` on; the WebUI hides them
  otherwise.

</details>

### Attention kernel (`attention_backend`)

The DiT blocks run PyTorch's scaled-dot-product attention.

- `torch` lets PyTorch pick the kernel (flash where it can).
- `cudnn`, `flash`, `efficient` and `math` put one first.
- `auto` (the default) puts cuDNN first on an Ada or Blackwell training GPU (RTX 40, RTX 50, B200; ai-toolkit uses it on
  Blackwell too) and lets PyTorch pick elsewhere.

<details><summary>How the choice is applied</summary>

- The choice is PyTorch's process-wide priority order, so every other kernel stays enabled behind the chosen one and a
  call it does not take (a mask, dtype or head size) runs on the next.
- Until v2.3.1 the choice switched the other kernels off during each DiT call, which broke a VAE decode running in
  another thread at that moment (samples and probes split over two GPUs): Krea 2's fp32 VAE attention found no kernel
  enabled ("No available kernel").

</details>

<details><summary>Measured speed of cuDNN</summary>

Measured on the RTX 5060 Ti, 1 MP, batch 1, 20 steps (median of steps 6-20), two runs each:

| model | PyTorch's pick | cuDNN | loss (both) | peak memory (both) |
|---|---|---|---|---|
| Krea 2 nvfp4 | 9.40 / 8.56 s per step | 7.90 / 6.70 s per step (-16% / -22%) | 0.0725 | 14.3 GB |
| MOSS-Image int8 | 6.66 / 6.65 s per step | 5.27 / 5.28 s per step (-21%) | 0.801 | 12.9 GB |

On the RTX 4060 Ti (Ada), Qwen-Image 2.1 int8, batch 1, 25 steps uncompiled (median of steps 9-25), two runs each:

| size | PyTorch's pick | cuDNN | loss (both) | peak memory (both) |
|---|---|---|---|---|
| 768x768 (0.6 MP) | 3.77 / 3.78 s per step | 3.56 / 3.61 s per step (-5%) | 0.2469 | 14.0 GB |
| 1024x1024 (1 MP) | 7.86 / 7.84 s per step | 7.12 / 7.14 s per step (-9%) | 0.226 | 13.9 GB |

</details>

So `auto` puts cuDNN first on Ada too (since v2.21.0). Ampere and Hopper are not measured, so `auto` leaves PyTorch's
pick there; set `cudnn` to try it on any card: the log says which kernel runs.

<details><summary>When cuDNN's kernel fails while a run trains</summary>

cuDNN's kernel can also fail while it runs, which PyTorch does not catch (seen on MiniMax-H3:
`Expected mha_graph.execute(...).is_good() to be true, but got false`).

Since v3.6.2 the trainer then switches cuDNN attention off for the rest of the run, drops the compiled blocks (their
graphs call cuDNN's kernel by name) and trains the step again on PyTorch's pick; the log says so.

Set `attention_backend: torch` to skip the detour on the next run. This covers training steps only: a sample or probe
render that hits the error still fails.

The backend's name is also part of torch.compile's cache keys from v3.6.2 on, so a run with another backend never gets
the first one's graphs back from the compile cache (older cache files compile once more).

</details>

### INT8 attention in MiniMax-H3-Image samples (`sample_int8_attention`)

The MiniMax-H3-Image files from Comfy-Org carry `attn.comfy_attention.config` = `comfy_kitchen_int8` in each of the 50
blocks (not in the token refiner), so ComfyUI runs those blocks' attention through comfy-kitchen's INT8 kernel
(NVIDIA's: Q and K rotated and quantized to int8, V to int8, the softmax weights to uint8, the softmax in fp32).

With `sample_int8_attention: true` (Train tab, Attention kernel: "INT8 attention in samples (H3 Image)"; off by default)
samples, probes, LoRA tests and remote renders of such a file use the same kernel in the same blocks, so a sample
matches the same seed in ComfyUI more closely.

<details><summary>How close it comes to ComfyUI</summary>

- Fizgig measured 22 dB (PSNR) against ComfyUI without it and 27 dB with it; no such measurement has been made here yet.
- `scripts/check_int8_attention.py` renders once with and once without it and, given a ComfyUI render of the same seed,
  prints the PSNR of each: run it before turning the setting on.

</details>

- Needs the optional package `comfy-kitchen` (version 0.2.42 and later have Windows and Linux CUDA wheels) and an NVIDIA
  GPU of compute capability 7.5 or newer.
  - Since 4.91.0 `install.sh` installs it (`comfy-kitchen>=0.2.42,<0.3`) as a separate step after the requirements, so
    vast.ai rentals have it: new ones at provisioning, running ones at their next Update (the changed `install.sh`
    reruns the install).
  - A failure there only prints a warning; `RULZ_NO_COMFY_KITCHEN=1` skips the step.
  - It does not depend on torch, so the image's torch stays.
  - On Windows, `install.bat` does not install it: `venv\Scripts\pip install comfy-kitchen`.
  - Without them the log says so once and samples use normal attention; the run never fails because of it.
  - A kernel error while rendering also drops back to normal attention for the rest of the process, with one warning.
- Training is unchanged. Only the render path switches it on, for the length of one sample, on the block attention
  layers the file names; a training step takes the normal attention even in the same process, and torch.compile keeps
  its training graphs (a render with the setting on compiles one more graph per sample size).
- It does nothing for a folder or any other model, and nothing for a file without that config (the log says so once).
- The kernel is approximate (about 1.6% relative error per call): the picture differs a little from the setting-off
  render by design, as ComfyUI's does.
  - The CPU tests check the switching and fallbacks with a pure-torch stand-in of the maths
    (`rulztrainer/int8_attention.py`, `reference()`), not the real kernel.
  - On a GPU only through `scripts/check_int8_attention.py` (2026-12-02, RTX 5090, comfy-kitchen 0.2.42, the int8 H3
    Image file): the file asked for INT8 attention in 50 layers, the kernel ran without a fallback, both renders were
    clean and differ by 18 dB from each other (same subject, shifted framing).
  - Not compared with ComfyUI's render, not run inside a training run.

### Speed boost in MiniMax-H3-Image samples (`sample_speed_boost`)

With `sample_speed_boost: true` (Train tab, Attention kernel: "Speed boost in samples (H3 Image)"; off by default) the
training samples of a MiniMax-H3-Image run render their first steps (2 of the usual 6) on a latent half as wide and half
as high, then the latent is grown to full size, with fresh noise in the new fine detail, and the remaining steps run at
full size.

The early steps only settle the coarse shapes, which fit on the small grid at about a quarter of the cost.

Only the training samples are boosted: likeness probes, self-training pictures and LoRA tests always render at full
size, and so does every other model (the log says once that the setting does not apply). Off, a render is bit-for-bit
what it was.

It has not been timed or compared with full-size samples on the real model yet: the CPU tests check the maths and the
schedule with a stand-in model only.

<details><summary>Where it comes from, and a known approximation</summary>

- The approach is SPEED ("Spectral Progressive Diffusion", Xiao, Chao, Yariv, Wetzstein, 2026), as used by LC Speed
  Boost (ComfyUI_LC123_nodes, MIT, (c) 2026 lonecatone23) and by Fizgig.
- The code (`rulztrainer/h3/speed_boost.py`) is RulZ's own, written from the maths.
- One known approximation: the step right after the grow starts between two of the model's distilled heads (about 0.94
  at 6 steps), and the heads are picked as for any step off the grid, from the nearest grid point (as ComfyUI does), not
  by the exact share of the step each head covers.

</details>

### Big renders, saved smaller (`sample_downscale`)

With `sample_downscale: 2` (Train tab, Samples: "Save samples at 1/n size"; 1 = off, the default; 1 to 4) every sample
and every likeness probe is rendered at the size you set and saved at 1/n of its width and height, each saved pixel the
plain average of an n x n block (PIL's box filter; a side n does not divide rounds up and its last block averages the
pixels that are there).

The probes are scored on the saved picture. It covers training samples, probes, prompt checks and the pictures a remote
render hands back (they run the same code); video clips, self-training pictures and LoRA tests are saved as rendered.

MiniMax-H3-Image is the reason. Community reports (banodoco Discord) say the model is tuned for 16 MP (about 4096 x
4096) and renders badly at 1 MP and below, and that the usual practice is to render big and scale down 2x a side.

Picking the MiniMax-H3-Image model on the Train tab moves the sample resolution to 16 MP (4096 x 4096 at 1:1; the list
now goes up to 16 MP), the probe size to 2048 and the downscale to 2 (samples saved at 2048, probes at 1024), and the
Wizard recommends the same three values.

This only happens while the three are still the previous model's starting values (1 MP, 512, 1): a value you changed
stays, and picking another model moves them back the same way.

These defaults are community reports and have not been measured here: a 16 MP render is also about 16 times the tokens
of a 1 MP one, so check the time and memory of a sample on your card.

### Your own noise levels for samples (`sample_sigmas`)

`sample_sigmas: "1.0, 0.75, 0.5, 0.25"` (Train tab, Samples: "Sample noise levels"; empty = off, the default) sets the
exact noise levels every training sample steps through, 1 being pure noise. This one makes a 4-step sample: one model
call at each level, then the step to 0, which is added for you.

Use it to preview a LoRA on the levels a step-distilled LoRA or a ComfyUI workflow uses (its ManualSigmas node takes the
same numbers). The setting and its rules come from AI-Toolkit:

- Text with commas or spaces, or a YAML list. A list with a value above 1 is read as timesteps from 0 to 1000:
  `1000, 750, 500, 250` is the same list.
- Values are held to 0..1, sorted from high to low, and duplicates and zeros are dropped. Text that is no list of
  numbers is refused before the run starts, in both UIs.
- Write the numbers with points. A list with decimal commas (`1,0, 0,75, 0,5`) is refused, because the commas would split
  it into other numbers.
- The numbers are used as they are: no shift on top, and `sample_steps` and `sample_shift` are not used.
- Before the start, the review's **Previews** row shows the levels as they were read. A list that starts below 0.9 gets a
  warning on both pages and in the log, because a sample starts from pure noise.

**Training samples only.** Likeness probes, held-out photos, self-training pictures and LoRA tests keep the model's own
schedule, so their scores stay comparable between runs.

| Model | With `sample_sigmas` |
| --- | --- |
| MOSS-Image, Krea 2, Qwen-Image 2.1, FLUX.2 Klein (9B and 4B), FLUX 3 Klein, FIBO 2.0, Z-Image, Anima, Ideogram 4 and 4.6, MiniMax H3, PAN 2, Wan 2.2 TI2V-5B, LTX-2.3 and 2.5 | Samples step through your levels, stills and clips. |
| P-H3-Image | Works too: its one output head reads any level. It is distilled for its own 8. |
| Wan 2.2 A14B (T2V and I2V) | Each level runs the expert it belongs to (high noise from 0.875 up, 0.9 for I2V) at that expert's CFG; the log names the expert of every step. With the Lightning LoRAs the list replaces their 4 levels, still at CFG 1. |
| SDXL | Refused: its noise levels are its 1000 training timesteps, not a scale from 0 to 1. |
| Ostris MGIT | Refused: it has no noise levels. |
| MiniMax-H3-Image | Refused: it has one output head for each of its own 6 levels. |

Checked with stand-in models on the CPU (every supported model is called at exactly the given levels and ends at 0). Not
run on real weights or a GPU yet.

### Step count of a distilled model

MiniMax-H3-Image is distilled for 6 steps (the checkpoint's own 6 noise levels, one output head each). At any other step
count the trainer reads that schedule at in-between points and Euler overcooks the picture, yet the generic defaults are
12 sample steps and 8 probe steps.

Samples or probes set to another count now log a warning when the run starts ("Samples render 8 steps, but
MiniMax-H3-Image is distilled for 6: ... set 6"); nothing is changed for you. The Wizard sets 6 for both.

(P-H3-Image is not covered: off its 8-step grid it switches to H3's own shift-12 schedule rather than reading the grid
at in-between points.)

### LCM-style sampler in MiniMax-H3-Image (`sample_sampler`, `sample_lcm_noise`, `sample_lcm_noise_end`)

`sample_sampler: lcm` (Train tab, Attention kernel: "Sampler (H3 Image)"; `euler`, the model's own, is the default and
renders exactly as before) swaps the update of every sample and probe render of a MiniMax-H3-Image run.

- Each step takes the model's clean estimate x0 = x - sigma * v and, except on the last step, puts it back at the next
  noise level with fresh Gaussian noise, x_next = (1 - sigma_next) * x0 + sigma_next * s * eps.
- The noise strength s goes in a straight line from `sample_lcm_noise` (0.95) on the first noisy step to
  `sample_lcm_noise_end` (0.90) on the last one.
- The noise comes from its own seeded generator, so a render repeats exactly.
- It works with the speed boost and with CFG as Euler does; other models ignore the setting.

The community finds this "less crusty" than Euler; that is a report, not something measured here, and the CPU tests
check only the maths with a stand-in model.

## Settings a model cannot use

Since 3.26.0, picking a model in the WebUI greys out the settings that model cannot use, on the Train tab and in the
Wizard, with an orange line under the setting: *Not available for SDXL: ...*. Picking another model turns them back on.
One table (`rulztrainer/capabilities.py`) holds every rule, and the run-start check reads the same table, so the WebUI
and a run cannot disagree. There are two kinds:

- **Refused**: the run would fail or train something other than you asked. The setting is put back to its default (once,
  with a message naming it), a choice list loses the values the model refuses (for SDXL the optimizer list has no
  `keel5_fb`, `keel3_fb` or `hull`, the quantization list no `nvfp4`), and a config file that sets one stops the run at
  the start with the reason.

  <details><summary>What is refused today</summary>

  Today these are:

  - SDXL's (see [SDXL](#sdxl)).
  - Anima's: no full fine-tune, no text projection, no quantized text encoder (see [Anima](#anima)), where LoKr, LoHa,
    GLoRA, OFT, DeLoRA and DoRA are refused too (the LoRA file is kohya's plain layout; PSOFT and HRA save exactly that
    layout, so they are allowed on SDXL and Anima).
  - LTX-2.3's and LTX-2.5's (the settings that read the attention taps or the region maps, the `keel5_fb`, `keel3_fb`
    and `hull` optimizers, the identity loss, reward steps and the text projection).
  - Wan 2.2 A14B's (the same, plus what needs one model, since its two experts swap through the GPU, such as block swap,
    compile, a full fine-tune, two GPUs, races, the async helpers, seed soups and probe noise checks).
  - Clip frames above 1 on a model that is not a video model (the video models are PAN 2, MiniMax H3, Wan 2.2 TI2V-5B,
    Wan 2.2 A14B text-to-video and image-to-video, LTX-2.3 and LTX-2.5).
  - Ostris MGIT's (see [Ostris MGIT](#ostris-mgit-experimental-preview): it has no noise, so the settings that act on a
    noise reading or on the step's regions are refused).
  - Keel's timestep switches (`keel_lookahead_switch1` / `2`) on MiniMax-H3-Image, which trains on its 6 sampling noise
    levels as drawn.
  - Your own noise levels for samples (`sample_sigmas`) on SDXL, Ostris MGIT and MiniMax-H3-Image.

  </details>

- **Ignored**: the model never reads the setting, so it does nothing there. It is greyed out but keeps its value, so a
  switch to another model and back loses nothing.

  <details><summary>What is ignored</summary>

  These are:

  - The sampling **Shift** and skip-layer guidance (only MOSS-Image reads them).
  - SDXL's prediction and zero-terminal-SNR settings on every other model.
  - The clip mode on a model that trains on stills.
  - text-encoder quantization on SDXL and Ostris MGIT.
  - The token length on Wan 2.2 and LTX (each always encodes its own fixed length).
  - `resolution_shift` on MiniMax-H3-Image, SDXL and Ostris MGIT.
  - The weight average (EMA) and render helper on Wan 2.2 A14B.

  </details>

Configuration-race rows are not greyed out (they are free text); a row that sets a refused value is stopped by the same
check when the race starts.

<details><summary>Picking a model of another family resets the layer choices (since 4.65.1)</summary>

Since 4.65.1, picking a model of another family on the Train tab puts the LoRA's layers back to that model's defaults.

- The *Target layers* boxes tick the new model's default groups, *Blocks to train* goes back to every block, and a video
  model's *Layers photos train* and *Blocks photos train* are emptied.
- Each model names its layers and numbers its blocks its own way, so choices made for the previous model do not carry
  over (before, ticks you had changed stayed, so a switch from MiniMax H3 to Krea 2 kept H3's ticks).
- A message names what was reset when it was not the old model's defaults.
- Switching between variants of one model (Krea-2-Raw and Krea-2-Turbo) keeps your ticks, and loading a config or a
  previous run brings its own.

</details>

## Training resolutions and resolution step-up

*Training resolutions* is a list of megapixel values (`resolutions: [0.25, 1.0, 4.0]` in YAML; the WebUI offers 0.25 to
4 MP in 0.25 steps, 1 MP = 1024x1024).

Every image is bucketed to each selected area with its aspect ratio preserved (sides multiples of 16; 32 on Qwen-Image
2.1, the MiniMax H3 models, PAN 2, Wan 2.2 TI2V-5B, LTX and Ostris MGIT, 64 on SDXL), and latents are cached once per
image and resolution, so a second run at the same resolutions starts immediately.

<details><summary>Bucket limits and the old <code>resolution</code> field</summary>

- `min_bucket_side` / `max_bucket_side` now rescale the bucket uniformly before clamping.
- The minimum is capped at half the resolution, so a 0.25 MP bucket keeps ~512x512 of area (ai-toolkit style) instead of
  getting a 512 short edge.
- The maximum is raised to twice the resolution so 4 MP buckets keep their area too.
- A bucket is never longer than the model has positions for: 4096 px on Anima, 8192 px on Z-Image and FIBO 2.0. It is
  rescaled to that length with its shape kept. Only resolutions above 4 MP or a raised `max_bucket_side` get that far;
  before, such a run stopped at its first step, after caching.
- The old single `resolution` (a side length) still works when `resolutions` is empty.

</details>

With several resolutions selected and *Resolution step-up* off, all of them are mixed in every epoch (one item per
image and resolution, so an epoch is N times longer). Per-image loss watch, curriculum weights and exclusions are
keyed by image, so they apply to every resolution of that image.

**Resolution step-up** (`resolution_step_up: true`) trains the resolutions one after another, lowest first, and
lets the likeness probes decide when to move on:

<details><summary>How the probes decide</summary>

* every probe (`probe_every` steps) yields the smoothed combined face/body score; the first probe of a stage is
  that stage's baseline and a later probe counts as an improvement when it beats the stage's best by more than
  the noise band;
* after `step_up_patience` probes in a row without improvement (default 1) the batcher switches to the next
  resolution; a new stage starts with a fresh baseline, so a dip right after the switch does not count against it;
* at the highest resolution, `step_up_stop_patience` probes without improvement (default 1) stop training; the
  final LoRA is saved as usual and `<job>_best.safetensors` still tracks the best score over the whole run.

</details>

`steps` stays the hard upper limit. In this mode the plain early stop (`likeness_patience`) is not used; the
learning-rate control, curriculum and best-checkpoint actions keep working across stages.

The mode needs probes (`probe_every > 0` with face and/or body references); the trainer refuses to start otherwise.

The current resolution and stage are logged, shown in the monitor line and written to `likeness.jsonl` (`stage`,
`stage_best`, `stage_since_improve`) and to training states, so a resumed run continues at the same stage.

**Step up on the held-out photos** (`step_up_holdout: true`, since 4.141.0; off by default, experimental) has the
held-out photos decide instead of the probes. It needs `holdout_images` or `holdout_percent` (see "Region sweeps and
held-out photos"), which without it are still refused beside `resolution_step_up`:

<details><summary>How the held-out photos decide</summary>

* the score is the held-out photos' subject score from the region sweeps: what the model learns of the subject on
  photos it never trained on. A rise counts when it is more than half a point (the same band as `holdout_patience`);
* `step_up_patience` and `step_up_stop_patience` then count sweeps, not probes: one sweep an epoch unless
  `region_sweep_every` says otherwise. A stage's first sweep is its baseline, as a stage's first probe is. With the
  default of 1 a stage lasts at least two sweeps;
* the sweeps read every picture (held-out and training) at the highest resolution for the whole run, whatever stage is
  training.
    - One score therefore runs through every stage, `<job>_holdout_best.safetensors` compares like with like, and a
      sweep's reading is still against its own first sweep at one resolution.
    - A sweep costs what it would in a run at the highest resolution, also while the run trains at the lowest, and the
      gap between training and held-out pictures stays small until the last stage (the training pictures are not trained
      at that size before it);
* `holdout_patience` is replaced by `step_up_stop_patience` at the highest resolution, as `likeness_patience` is in
  the probes' mode; the log says so. The stop still waits while a Keel timestep switch is pending;
* the likeness probes are still required. If the sweeps cannot start (no parts maps) or fail during the run, the
  probes decide the step-up and the stop as they do without the setting, from a fresh baseline, and the log says so;
* a sweep that comes in late (read on the second GPU before a step-up) counts nothing for the new stage;
* a resume keeps the stage (the training state) and the stage's count (`region_sweep.json`, with the resolution the
  sweeps read at: a state read at another one is not carried on);
* not with `keel_lookahead_step_up` (one of the two steps the resolution up), not in a race, and not for LTX-2.3,
  LTX-2.5, Wan 2.2 A14B or Ostris MGIT. Keel's lookahead on the held-out photos (`keel_lookahead_holdout`) runs
  beside it and reads the same sweeps. Without `resolution_step_up` the setting is ignored.

The log names each decision: "Resolution step-up: the held-out subject score stalled for 1 sweep(s) at stage 1 (stage
best 31.2%)", and at the end "Held-out pictures: no better subject score for 1 sweep(s) at the highest resolution".
No run on a real GPU has tried this setting yet: it is tested on small stand-in models only.

</details>

## Training states

`save_state` (on by default) writes `output/<job>/state_XXXXXX/` folders (fp32 LoRA, optimizer, LR scheduler, RNG states
and the likeness controller) every `save_state_every` steps (0 = with each LoRA save, *Save now* included), keeps a
rolling `keep_states` of them (default 1; 0 = all), and writes the final state when training ends or is stopped.

A state takes about 3 times the size of the LoRA in fp32 with Adam.

Races and full fine-tunes keep no states.

Set `resume_state` to one of those folders to continue where it stopped. Start checks it first: a folder that is not a
complete state is refused (a folder holding states names the newest one inside), and so is a job folder that is itself a
state.

`resume_from` loads only LoRA weights from any exported file. A file that matches none of the run's LoRA layers (a LoRA
of another model or network type) is refused; one that covers only part of them, or holds layers the run does not make,
is named in the log with how many (since 4.47.0).

<details><summary>What a resumed run keeps</summary>

- A resumed run keeps the blocks of the LoRA it continues: with `lora_blocks` empty they come from what that run
  recorded, the state's settings or the file's metadata, so blocks the trainer picked itself (MiniMax H3's 20-49 on
  stills, `still_lora_blocks` without clips) carry over to the WebUI's out-of-memory restart and to a resume set up from
  the job's `config.yaml`.
- A resumed run carries on with the likeness scale, best scores, patience, smoothing, learning-rate factor and face bias
  it had, and only a probe above the best files already in the job folder replaces them, even when those are newer than
  the state.
- A state saved by an older version has no controller: its scale and patience start over, and the log says so.
- The per-image loss watch goes on with every image's record (throttle, verdict, history) and the expected loss per
  noise level.
  - An image whose caption changed starts as new, and so does one the state does not know (images are told apart by their
    path).
  - A state saved by an older version holds no records, so there the loss watch starts fresh, and the log says so.
- The identity- and body-alignment projectors and their optimizer go on when the alignment layer, `face_model`,
  `id_align` and `body_align` are the same as before. If one differs they start fresh, and the log says so.
- The held-out photos stay the same ones, whatever was added to the dataset or removed from it since (see
  [held-out photos](#region-sweeps-and-held-out-photos-experimental)).
- The image order starts fresh.

</details>

## When something goes wrong

- **Broken gradients.** A step whose gradients hold a NaN or an infinity is left out, so nothing of it reaches the LoRA
  or the optimizer's moments; before, one such step ruined the LoRA for the rest of the run while training went on.
  - It still counts as a step, and the log and the status say how many were skipped. The log line names the pictures
    the step trained on (up to four): one picture that is in every such line is the likely cause.
  - 25 in a row end the run with an error (it is diverging; its LoRA is still healthy and gets saved).
  - While a race is undecided it goes on, because that configuration's probes drop it; a race's winner training on alone
    stops like any run.
  - The identity loss line of the loss chart leaves such a step out. Before, one of them made the log's identity loss
    average, and the rest of that line on the classic page, `nan`.
- **Broken caches.** A latent or caption cache that holds a NaN or an infinity is not written. The run stops and names
  the picture; before, the file stayed on disk and every step with that picture was left out, in later runs too. Caches
  from earlier versions are not checked: **Force re-cache** makes them again.
- **A run that fails.** After an error the weights are still in memory, so the run saves them first: a normal checkpoint
  of the last finished step and a training state to resume from. A race saves the configurations training at that
  moment, with no state. A LoRA that holds non-finite weights is not saved.
- **A run that runs out of memory** (3.9.0, `oom_retries`, default 3; 0 = off).
  - A step that runs out with blocks keeping their activations is trained again with fewer of them, as before. What the
    failed try held is given back first, and its pictures count once in the loss watch and the region watch (before,
    they counted twice). The same goes for a step trained again because cuDNN failed. Checked on CPU only.
  - Nothing of the failed try acts on the second one: Hull's region gains and the attention read for `attn_localize` are
    cleared, and the log's averages leave the failed try out. Before, the step's first picture could train with the
    region gains of the picture that failed.
  - A `race_parallel` race trains the same pictures again too, with the same noise. Before, it went on with the next ones
    and left the failed step's out until the next epoch.
  - When a run ends because GPU or system memory ran out anyway, the WebUI starts it again by itself, before the next
    queued run:

<details><summary>What it tries, in which order</summary>

  - GPU memory, with a training state of this run (the one the failed run saves, or an earlier one): it carries on from
    the newest state on the same settings, since memory that fragments over hours is the usual cause late in a run.
    - Out again within one state interval of that point: it carries on one step lighter.
    - The order: turn off `nvfp4_backward_cache`, gradient checkpointing on, no blocks keeping their activations
      (`checkpoint_keep_blocks: 0`), then an eighth of the model's blocks more block swap (at least 2).
    - When page-locking system RAM failed (`CUDA error: out of memory`) and `activation_offload` is on, that is turned
      off first: fewer kept blocks and more block swap would both page-lock more RAM.
  - GPU memory before the first state was due: one fresh start, one step lighter. Later, with no state to carry on
    from (a race, a full fine-tune, `save_state` off), it stops: a fresh start would throw away the steps trained.
  - System memory (Python's `MemoryError`, Windows' "paging file is too small", or Linux killing the process): one
    try from the newest state on the same settings, then it stops, since more block swap would take more RAM.

It never changes the batch size, the resolution or the precision, since those change what the run trains; when nothing
lighter is left, the log says what to change.

Each try is kept in `oom_recovery.json` in the job folder (a restarted WebUI keeps the count), the failed try's logs are
kept as `train_oom1.log` and `console_oom1.log`, and the new `train.log` opens with what was tried.

Only runs the WebUI started or reattached to while they ran are retried; a run you killed or stopped never is.

The new field is in Advanced, *Resume and training states*. After Fizgig 9.6's out-of-memory recovery; it has not run on
a real out-of-memory failure yet.

</details>

- **A render that fails.** A sample round, a probe or a self-training round that fails (out of memory, say) is logged
  with its traceback and training goes on without it. A failure before the first step still stops the run: nothing is
  lost, and it is usually a setting.
  - In a sample round only the picture that failed is missing: the others are saved and scored as usual, and the log
    names the prompt. The round counts as failed only when no picture came out. After OneTrainer's #1688.
  - When a sample runs out of GPU memory, the pictures of that size and larger are left out of that round and smaller
    ones still render; with several GPUs, one that has the room renders them. The next round tries them all again.
  - A probe round still counts as a whole, since its score compares a fixed set of pictures.
- **Whole files.** LoRA files, training states, full fine-tune deltas, cached latents, text features and region maps
  are written to `<name>.tmp` and moved into place, so a crash or a full disk never leaves a torn file or costs the
  last good `<job>_best`.
- **Changed pictures.** Cached latents and region maps are named after the picture's path, modified time and size, so a
  picture replaced in place is encoded again instead of training on the old one. The first run after this change
  encodes each dataset once more; the old files stay in `.rulz_cache` until you delete the folder.

## Checkpoints to keep (`keep_checkpoints`)

`save_every` writes a LoRA or LoKr file every N steps, or every N epochs with `save_every_unit: epochs`
(`<job>_000250.safetensors`, and `_r<rank>` files beside it for a fine-tune's extra ranks).

`keep_checkpoints: N` keeps only the newest N of those and deletes the oldest each time a new one is saved; 0 (the
default) keeps them all.

**Never deleted:** the final file (`<job>.safetensors`), the best-likeness file (`<job>_best`), a race's dropped and
winner files and the training states. States have their own `keep_states`.

<details><summary>Units, races and job names used again</summary>

- Since 4.149.0 each interval has its own unit: `save_state_every_unit`, `sample_every_unit`, `probe_every_unit`,
  `region_sweep_every_unit`, `training_maps_every_unit`. The log says how many steps the epochs come to. A race counts
  its probes in steps.
- In a race each configuration keeps its own newest N.
- Since 3.18.0 both count only this run's own files (and the ones it resumed from): a job name used again no longer
  makes each new save give way to the old run's higher-numbered files, and a fresh run leaves an earlier run's files
  alone.

</details>

The WebUI's *Checkpoints to keep* field is in Saving & samples.

**Keep newest N for a finished run.** On the Previous Runs tab, tick one run and press *Keep newest N...*, give a number
and confirm the dialog, which says how many files and GB will be moved. The step checkpoints beyond the newest N are
moved, not deleted, into `_trimmed_<YYYYmmdd-HHMMSS>/` inside the job folder.

Delete that folder to free the space, or move the files back.

Not tried in the WebUI on a real run yet.

<details><summary>What is moved and what stays</summary>

- The step checkpoints beyond the newest N of each set (named as above, with a fine-tune's `_r<rank>` files and a Wan
  expert pair going together) are moved, because Linux, Docker and vast.ai have no Recycle Bin.
- The final file, the best files (`_best`, `_best_face`, `_best_body`, `_holdout_best`), the state folders and every
  file that is not a step checkpoint stay.
- A job that is running or waiting in the queue is refused.
- The logic is `rulztrainer/trim.py` (`trim_checkpoints`, which also gives a dry-run plan). It counts every step file in
  the folder, so for a job name used again the older run's files are counted too.

</details>

**What a saved file's metadata says (since 4.7.0).** Every LoRA, LoKr and extracted fine-tune file carries the standard
kohya `ss_*` training keys and the run's settings as `rulztrainer_config`. In a fine-tune continued with fewer layers,
the targets and blocks there are those of all the layers in the file.

The private parts are left out: folders and file paths, prompts, captions, trigger and class words, and anything named
like a token, key or URL.

The best files (`_best`, `_best_face`, `_best_body`, `_holdout_best`, a person's best) and the files of race
configurations that left the race (`_dropped`, `_final`) carry them too, each race configuration its own settings. Such
files from older versions name the step, the score and the architecture, but no base model and no settings.

<details><summary>The keys in full</summary>

- Kohya keys: `ss_seed`, `ss_learning_rate`, `ss_lr_scheduler`, `ss_optimizer`, `ss_max_train_steps`,
  `ss_batch_size_per_device`, `ss_gradient_accumulation_steps`, `ss_resolution`, `ss_training_comment`, and where known
  `ss_num_epochs`, `ss_epoch`, `ss_num_train_images`, `ss_num_reg_images` and `ss_background_kept`.
- Before 4.7.0 the whole config went in, so a shared file showed the folders it was trained from and its prompts.
- An HRA file also carries `rulztrainer_network` = `lora` and `rulztrainer_trained_as` = `{"kind": "hra", "rank": r}`
  (see [HRA](#hra-network_type-hra)).

</details>

## Weight average (`lora_ema`)

At batch size 1 each step pulls the LoRA toward the image it just saw, so a checkpoint carries the tail of the shuffle.

With `lora_ema: 0.98` (the default; 0 = off) every checkpoint, sample, likeness probe and `_best` file is made from a
running average of the LoRA over roughly the last 1 / (1 - decay) images (50 at 0.98), while training goes on with the
raw weights.

<details><summary>How the average is counted, saved and resumed</summary>

- The decay is per image, so the window is the same at any batch size, gradient accumulation or number of GPUs.
- It warms up over the first few hundred images and is capped at a quarter of a short run.
- Training states keep the raw weights in `lora.safetensors` and the average beside them, so a resume continues both; a
  state without one starts the average from the resumed weights.
- The average costs one fp32 copy of the LoRA (about 0.2 GB at rank 16) and under a millisecond or two per step.

</details>

**Where the average is kept (`ema_on_cpu`, since 4.61.0): `auto` (default), `on` or `off`.**

- `on`: the fp32 copy lives in system memory: after each step the weights are copied into pinned memory without waiting,
  and a background thread averages them while the next step trains, with the same numbers as on the card.
- `auto` does that when the copy is at least 256 MiB (a LoKr factor 8 on Krea 2 is about 0.8 GB), or at least 32 MiB
  when blocks are swapped; a rank-16 LoRA's copy stays on the card.
- `off` keeps it on the card as before.

<details><summary>Races, the memory plan and what was measured</summary>

- A race keeps its averages on the card.
- The memory plan leaves an average kept in system memory out of the card's count (the 256 MiB rule only).
- Fizgig measured about 1 GB less on a 16 GB card this way; **it has not run on a GPU in RulZ AI Trainer yet** (CPU
  tests only).
- The training log's weight average line says where it was kept and why.

</details>

<details><summary>Why 0.98: Fizgig's measurement</summary>

The default follows [Fizgig](https://github.com/shootthesound/Fizgig)'s measurement on MiniMax H3 (4-way A/B, 50 epochs,
same dataset and seed).

- Decay 0.98 scored 61.5% likeness over epochs 41-50 against 56.5% without an average, with the swing between epochs
  down from 3.9 to 1.6 points.
- 0.99 smoothed without lifting it.
- 0.995 averaged over so many steps that it lagged the run and finished below no average.
- Fizgig uses 0.98 for Krea 2 and MOSS-Image too; it has not been measured on the models here.

</details>

## Weight noise (`weight_noise`, since 3.55.0, off by default)

After every optimizer step, small Gaussian noise is added to the LoRA's own weights. The noise goes on the weights, not
on the gradients, and leaves the optimizer's state alone. This is ported from the
[ai-toolkit-perceptual](https://github.com/BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual) fork of ai-toolkit (MIT).

Its authors report that it pushes training toward flatter minima, spreads learning over more of the LoRA's rank (+20%
stable rank on one Flux 2 Klein 9B LoKr run) and resists overcooking on small datasets.

**None of that has been measured in RulZ AI Trainer yet**: race it against off before relying on it.

```yaml
weight_noise: 0.0125            # sigma; 0 = off (0 to 0.1). The port's pick; 0.01 to 0.017 was its useful range
weight_noise_mode: relative     # relative: sigma x each tensor's own RMS | absolute: sigma as it is
weight_noise_bound_norm: false  # scale each tensor back to its pre-noise norm after the noise
```

- **Relative** (the default) scales the noise to each tensor's size. A LoRA-up tensor starts at zero, so it gets no
  noise until it has learned something.
- **Relative noise can let the weight norm creep up over a long run**, because a tensor that grows a little draws a
  little more noise. `weight_noise_bound_norm` stops that. The train log shows `weight norm` and `noise norm` every
  few steps: a weight norm still climbing after the loss has settled is the sign to turn it on.

<details><summary>Order, randomness, where it applies and racing</summary>

- **Order and randomness.** The noise is applied after the step and the weight average (`lora_ema`) update, so the
  average smooths it out.
  - It is applied on the primary GPU before the other GPUs copy the LoRA.
  - Steps skipped for non-finite gradients get none.
  - It has its own random generator, seeded from the run's seed and the step, so turning it on changes no other random
    draw (data order, timesteps, dropout), and a resumed run draws the same noise as an uninterrupted one.
- **Where it applies.** LoRA, LoKr, LoHa, GLoRA and DeLoRA (its A and B, not lambda) tensors, and PSOFT's rotation. Of
  the combined kinds, the LoRA and LoKr parts.
  - DoRA's magnitude vector and PSOFT's two scale vectors are left alone.
  - It does nothing on OFT and BOFT (rotation generators, not plain weights), on HRA (Householder vectors, not plain
    weights) or on a full fine-tune, and the WebUI greys the controls there with the reason.
- **Racing.** `weight_noise`, `weight_noise_mode` and `weight_noise_bound_norm` can vary per configuration in a race,
  for example `weight_noise=0` against `weight_noise=0.0125`.

</details>

- **Mid-run checkpoints.** The fork's authors note that samples can look worse mid-run with noise on (extra limbs,
  body horror) before the run settles, and that the best checkpoint often sits in a narrow window. Keep the held-out
  best marker or frequent saves on.

## Module dropout (`module_dropout`, off by default)

Each training batch, every LoRA module is skipped as a whole with probability p: that layer then gives the base model's
own output and takes no part in the batch's gradient. The modules that are kept have their output multiplied by 1 / (1 -
p), so on average the LoRA keeps its strength.

This is Drop-LoRA-Path ([Samar Khanna, November 2026](https://www.samarkhanna.com/blog/2026/lora-regularization/), code
MIT). The author measured it on language models only: **not measured in RulZ AI Trainer yet**, so race it against off
before relying on it.

```yaml
module_dropout: 0.1             # 0 = off (0 to 0.9). 0.1 to 0.3 is the range to try
```

- **When it might help.** On a small set that is seen many times, where a LoRA can overfit. Try 0.1 to 0.3.
- **Not `lora_dropout`.** That setting drops values at the adapter's input inside a layer. This one skips whole layers.

<details><summary>Randomness, torch.compile, where it applies and racing</summary>

- **One draw per batch.** The paper draws per example; at batch size 1 the two are the same. At least one module always
  stays on, so a batch always has a gradient.
- **Off is off.** At 0 the run is exactly the run without the setting: no random number is drawn and no layer is
  touched.
- **Randomness.** The draw has its own generator, seeded from the run's seed, the step, the model copy and the batch's
  place in the step. No other random stream moves, and an out-of-memory retry or a resumed run repeats the draw. Rows of
  a race with the same seed share it: a module skipped at 0.1 is also skipped at 0.3.
- **Only training sees it.** Likeness probes, samples, saves, region sweeps, training maps, block audits and the LoRA-off
  passes (the region prior, LoRA Isolation) use the whole LoRA or the frozen model as before.
- **Gradients.** A skipped module that no batch of the step used ends the step with no gradient at all (not a zero), as
  a layer left out of a mixed run's batch of stills does, so no optimizer moves it. With data parallel, the copies may
  skip different modules; their gradients are summed.
- **torch.compile.** A run (or a race with any such row) that uses it trains without torch.compile, and the log says
  so: the modules' strengths change every batch, which a compiled block would recompile each time.
- **Where it applies.** Every adapter kind (LoRA, LoKr, OFT, BOFT, LoHa, GLoRA, DeLoRA, PSOFT, HRA, the combined kinds
  and DoRA), also with `fused_lora`. It does nothing on a full fine-tune (no LoRA modules), and the WebUI greys the
  control there with the reason.
- **Racing.** `module_dropout` can vary per configuration, for example the rows `module_dropout=0`,
  `module_dropout=0.1` and `module_dropout=0.3`. It does not change a row's shape, so it is allowed in a relay race
  (`race_follow`) as `lora_dropout` is.
- **The log.** At the start of training, one line per configuration that uses it: the rate, the number of modules, the
  1 / (1 - p) factor and how many modules the first batch skipped.

</details>

## Samples and monitoring

**Two notices about the run** can stand above the Monitor's charts (in the new UI, on the run's page).

<details><summary>What the two notices say</summary>

- **Settings that are off or have no effect**, and why. For example: `body_loss_weight` without person masks, an
  identity loss that did not load, or `lora_dropout` with an adapter it does not act on. The training goes on without
  them.
- **Something failed while the training goes on:** a save, a probe or a round of samples. The notice goes away once the
  same job works again. `train.log` has the details.

</details>

- `sample_seed` is the seed of the first prompt; with `sample_walk_seed` each further prompt uses seed + 1.
- A prompt line that ends in `--seed 77` (also `--seed=77` or kohya's `--d 77`) renders on seed 77 at every sample point
  instead, so a prompt with the trigger word and the same prompt without it can share a seed; the other prompts keep the
  seeds they had.
- Any other flag at the end of a line is dropped, and a `--` inside the sentence that no letter follows stays in the
  prompt.
- `{trigger}` in a prompt (since 4.154.0, as in Fizgig) is filled in when the run starts.

<details><summary>What <code>{trigger}</code> becomes</summary>

- It is filled in with `trigger_word`, else the first dataset's own trigger, else the first word of the first caption.
- With none of them it is taken out together with the comma beside it (`{trigger}, a photo of a woman` renders as
  `a photo of a woman`).
- The log says which word it read, and the saved config keeps the placeholder, so one prompt list serves every run.
- The other prompts the app writes for a run read the same word (the run's, else the first dataset's): the automatic
  test, the preset prompts, the default prompts of self-training and of the reward stage, and a workflow's test and
  training. Before 5.29.0 they read `trigger_word` alone, so a run with its trigger on the dataset got prompts without it.
  With several datasets that each have a trigger, write self-training and reward prompts of your own to name them all.

</details>

<details><summary>Prompts that follow your trigger word, and recipes</summary>

- **The prompts the app wrote follow the trigger word** in the Wizard and on the new UI's Train page: the Identity
  preset's two probe prompts and the suggested sample prompts. They change when you type the word, when you set it on a
  dataset, and when you pick another dataset.
  - A prompt you wrote or edited is never changed. The Train page also leaves the prompts of a config you loaded, of a
    run you run again and those **Suggest prompts** wrote. The Wizard changes such a prompt only while it reads word for
    word as the app wrote it.
  - Before 5.29.0 only the **Trigger word** box did this, and only for the probe prompts. With the trigger on the
    dataset, the next person's run could be scored and sampled with the last person's word.
- **Suggest prompts** in the new UI reads a dataset's trigger word too, as the Wizard's button does.
- **A recipe of your own** keeps `{trigger}` where a prompt or a crop caption names your trigger word.
  - Applying it writes the new run's word in the probe, self-training and reward prompts ("the character" while there is
    none, with a note if you wrote the prompt yourself). In your own sample prompts and crop captions `{trigger}` stays,
    and the run fills it in when it starts.
  - A recipe saved before 5.29.0 holds the word itself. It is replaced when at least two of the prompts the app
    wrote in it name the same word. If not, its prompts stay as they were saved, and a note lists the ones that may
    still name the last subject.

</details>

`sample_before_training` renders a sample set at step 0 for comparison. The log reports each prompt and the Monitor page
shows the sampling step.

The Monitor shows one view at a time, under the run's numbers (status, stage, step, loss, learning rate, time left) and
the machine's per-GPU VRAM and load, disk and memory, which stay in sight on every view.

- **Overview** (the queue, a race's table, the likeness chart and the loss with its smoothing slider).
- **Images** (the probe images and the samples by step; a race's configurations side by side).
- **Details** (a race's held-out subject scores, the samples' identity similarity, the gradient norm, the per-image loss
  watch and the region watch, each when the run has it).
- **Log & files**: the log and the run's downloads.

The view you used last opens again.

<details><summary>The run strip: is the run alive, slow or stuck?</summary>

- A **run strip** under the tabs shows the state, job, step, progress and time left on every tab, and the browser tab's
  title carries the progress, so a background tab still tells you how far the run is.
- While a run is going, a second line in the strip tells a long step from a stuck one.
- It shows how long the current stage has run, how far it is when the stage says (the face references, model downloads
  and the other loaders report it), the trainer's CPU use in cores against the CPUs the machine allows ("1.3 of 11.5
  cores": on vast.ai the container's CPU quota), how long since its status or log last changed, and the newest log line.
- Before the first step the strip's bar follows the stage (it moves when the stage gives no count) instead of sitting at
  0%, and the Monitor's *Stage* tile says the same.
- With no status update and no log line for 10 minutes the line turns amber: compare the CPU and the GPU load to tell a
  slow step from a hung one.

</details>

The chip at the top right shows the free space of the drive with your runs and models: amber under 15 GB, red under 5
GB, with a banner on the Monitor (a save that does not fit ends the run).

*Log & files* has an auto-scrolling log and, under *Saved files*, the run's downloads.

- Pick any LoRA in the job folder (the checkpoints, the best and the final file, newest first) and *Download* it.
- *All LoRAs (.zip)* packs every one into one archive.
- *Logs and settings (.zip)* packs `train.log`, `config.yaml`, `status.json`, the likeness scores and the run's other
  text files.
- *Probe images (.zip)* and *Sample images (.zip)* pack every probe image and every sample image of the run (every step,
  and each configuration of a race) as the job folder's `probes/` and `samples/` hold them.

So a run on a rented or remote GPU hands its LoRAs straight to the browser.

Only files inside a run's folder (one with a `status.json`) are served. Every Monitor chart folds away like the other
sections.

<details><summary>What the Overview and the image galleries show</summary>

- The *Overview* puts the likeness before the loss: the queue, the race (when there is one), *Likeness probes &
  controller*, then the loss chart.
- The probe and the identity sections lead with their current scores as small chips (combined, face, body, the best so
  far, probes since the best, the controller's learning-rate factor and face bias).
- *Probe images* and *Sample images* show one training step at a time: the arrows and the step list go back through
  every step the run kept (the newest is shown, and followed, until you pick another; *Newest* goes back to it), each
  image with a short title (*Prompt 2*, *Face probe 1*, or the configuration in a race) and its scores.
- A click opens it full size, where the arrows (or the arrow keys) step through that step's images.
- The charts' legends wrap instead of paging.
- On a phone the stat tiles sit two to a row, the galleries show two images across, the charts grow to keep their plot
  below a long legend, and the bottom bar shows *Add to queue* and *Kill* as icons.

</details>

`compile_model` (default `auto`, see [torch.compile](#torchcompile-compile_model)) runs the DiT blocks through
torch.compile (skipped with a warning if triton is not installed; `triton-windows` from requirements.txt provides it on
Windows).

<details><summary>How the blocks are compiled</summary>

- No C++ compiler is needed: the blocks are compiled with Dynamo's `specialize_float` so the LoRA scale and multiplier
  stay Python constants instead of becoming CPU tensors (which would make Inductor emit C++ and fail with
  "InvalidCxxCompiler: cl is not found" on a machine without MSVC on PATH).
- The fused W8A8 kernels run eagerly behind a graph break, so int8 layers keep their fused triton path inside compiled
  blocks.

</details>

**Learning rate** (since 4.168.0). With a self-tuning optimizer (any Automagic or Keel) the *Learning rate* chart draws
the rate over the run, read every 20 steps.

When the optimizer adapts more than one (Automagic 5 and Keel 5 with `automagic_depth_rates` on: one for the early and
middle layers and one for the late ones; any of them with `automagic_groups: by_type`: one per group), there is a line
for each and the tile names them.

A race shows the configuration it is training.

**Gradient norm** (after musubi-tuner's `--log_grad_metrics`). Every step's gradient norm before clipping goes to the
log line (`grad 0.412`, or `grad 3.2 (clipped)` above `max_grad_norm`) and to the Monitor's *Gradient norm* chart, with
the clip limit as a dashed line and how many of the last 100 steps were clipped.

- A steady line is healthy.
- Spikes that keep growing, or a line that sits on the clip limit, mean the learning rate is too high; that usually
  shows here before the samples go bad.
- A step whose norm is not finite is counted (`nan` in the log) and left out of the chart.
- It is measured with or without clipping (`max_grad_norm: 0`), at no noticeable cost.
- A race's chart follows the configuration that trains.

## Identity similarity for character LoRAs (face + body)

Pick reference images on the Dataset tab (*Face ref* / *Body ref* toggles) or list them as `face_refs` / `body_refs`.
After every sampling pass each sample is scored and the results go to `face_scores.jsonl`, the Monitor chart and the
sample captions.

**Add a training dataset** (since 3.49.0), under each reference field on the Likeness section and in the wizard, lists
the datasets ticked for the run and adds the chosen one's folder as a new line (a folder counts as all its images), so
you need not type its path. Typed paths still work.

<details><summary>How each score is measured</summary>

- **Face**: the largest face in the sample is embedded with InsightFace (ArcFace, `buffalo_l`) and compared by cosine
  similarity to every reference face; the best match is reported as a percent (cosine x 100).
  - For ArcFace, 50%+ generally means the same person; a typical reference's best match among the others is shown as the
    realistic ceiling.
  - Since 3.19.0 samples and likeness probes are left unscored (the log says why) when a second face is at least 60% the
    size of the largest, which may then be the wrong person, or the largest face's shorter side is under 48 pixels.
- **Face model** (`face_model`): `buffalo_l` (the default, ArcFace R50 `w600k_r50`) or `antelopev2` (ArcFace R100
  `glintr100`, about 360 MB, downloaded once).
  - It changes the face score of the probes, samples, reward stage and self-training; the dataset's face analysis,
    identity alignment and the identity loss stay on `buffalo_l`.
  - On one woman's 10 face references and the 1,000 face probes of 26 MOSS-Image runs (gaps in seed-noise units):

  | Face model | Noise (one seed) | Her photos over the base model's faces | Rise with training (last 3 probes) |
  |---|---|---|---|
  | `buffalo_l` | 4.7 | 13.5 x noise | 11.5 x noise |
  | `antelopev2` | 3.6 | 18.6 x noise | **15.7 x noise** |

  The R100 showed training progress about 1.4x as clearly. Its numbers are on its own scale (her references' best
  match 0.77 against 0.73), so compare runs within one face model.
- **Body** (`body_score: appearance`, the default): the body from the neck to mid-thigh, turned upright, cut out from
  the background and without the head, embedded with DINOv2 and compared with the reference photos that show the same
  part of the body; the best match is reported as a percent (details under *Body score* below).
  - Body references should include three-quarter or full-length shots.
  - Samples that show no hips (portraits) or too little of the window get no body score.
- **Body** (`body_score: anchored`): the same body window with its photographic look taken out, embedded by SigLIP 2 and
  DINOv2, scored as how far it has moved from the base model's people (the step-0 probe's body renders) toward the
  references: 0 = the base model, 100 = the references' mean (details under *Body score* below).
  - It needs the step-0 body probe, which it renders with 8 seeds.
- **Body** (`body_score: proportions`): MediaPipe pose landmarks give scale-free proportion ratios (shoulder/hip width,
  torso/leg length, upper/lower leg, upper arm/forearm, head/shoulder width, leg/height...).
  - With `body_backend: mediapipe+sam3`, a SAM 3 person mask adds silhouette widths at the shoulder, waist, hip and
    thigh levels (normalised by body height) plus waist/hip and shoulder/waist, which captures build rather than only
    bone proportions.
  - A median profile over the body references is the target; a sample scores by how close its ratios are (20% deviation
    on a ratio ~ 61%).
  - Silhouette features are only used when the skeleton confirms a full-body view, and samples without a usable pose get
    no body score.
  - Body references should be full-body, upright, fairly neutral poses, and the same goes for the sample prompts you
    want body-scored.
- **Body** (`body_score: skeleton3d`, `smplx` or `smplx_ratio`): proportions measured so that the pose does not
  change them, against the references' own spread or median (details under *Body score* below).
- **Combined**: `face_weight` x face + `body_weight` x body (defaults 0.7 / 0.3; whichever is available).

</details>

<details><summary>Model downloads, and when scoring cannot start</summary>

- Model downloads (the InsightFace pack, the MediaPipe pose model and SAM 3) happen on first use with a progress bar in
  the UI (reference checks) and in the status line during training.
- Since 4.123.1 a small scoring model fetched from a plain web address (the InsightFace pack, the MediaPipe models, the
  AdaFace, FaceNet and SSCD weights) is tried up to four times, switching between Python's own downloader and `curl`
  where the machine has it: on one rented machine Python could not reach GitHub while `curl` could.
- When face or body scoring still cannot start, training goes on without those scores, and the Monitor shows a warning
  that says what is off, why, and what to do (status key `likeness_notice`); before that version only the log said so.

</details>

Requirements:

- `insightface` + `onnxruntime-gpu` (face)
- `mediapipe` (body).
- `facebook/sam3` is a gated Hugging Face model (accept the license, then `hf auth login`), or point `sam3_model` at a
  local transformers-format folder.

SAM 3 is kept in system RAM and moved to `body_device` only while scoring; on a GPU it runs in bf16 (1.7 GB of weights
instead of 3.4 GB, a 2.0 GB peak instead of 3.8 GB, person masks within IoU 0.9998 of fp32).

An image that runs out of GPU memory is segmented on the CPU, and the next one tries the GPU again.

## LoRA alpha and the learning rate (since 3.42.0)

A LoRA's update is scaled by alpha / rank, so alpha only changes how big the steps are: it acts like a multiplier on the
learning rate. RulZ AI Trainer's convention is alpha = rank (scale 1) with a learning rate of 1e-4.

**OneTrainer's presets set alpha differently:** they use rank 16, alpha 1 and 3e-4, which acts like 3e-4 x 1/16 = 1.9e-5
at alpha = rank, about five times lower than a copied "3e-4" looks.

**The readout.** When alpha differs from rank on a LoRA (DoRA included), the wizard's Learning rate setting and the
Train tab's optimization row show what the rate acts like at alpha = rank, in the warning colour when that is more than
3 times above or below the recommendation for the model; the run's start log, the run report's Network line and the
review of the run say the same. The readout changes nothing: defaults, saved configs and training are as before.

It is left out for a full fine-tune and for LoKr, OFT, BOFT, DeLoRA, PSOFT and HRA (they train at scale 1 whatever alpha
says), and for the combined kinds. Automagic, Keel, Hull and Prodigy set their own rate, so the learning rate field is
not the rate their weights get: the note says so instead of giving a number (alpha still scales their updates).

**Scale LR to alpha = rank (`lr_alpha_scale`, since 3.48.0, off by default).** With it on, the learning rate you enter
is treated as the rate at alpha = rank, and the run compensates so it behaves like that. The optimizer trains at the
entered rate x rank / alpha, and AdamW-style weight decay is divided by the same factor, so decay per step matches alpha
= rank too.

Example: rank 16, alpha 1, learning rate 1e-4 trains at 1e-4 x 16/1 = 1.6e-3 with weight decay 0.01 / 16 = 6.25e-4.

The checkbox sits under Learning rate in the wizard and on the Train tab, next to the alpha note; the note then gives
the trained rate and weight decay, and the 3x warning compares the rate you entered with the recommendation.

<details><summary>Where the trained rate is shown, and resuming</summary>

- The start log, the review and the run report show the rate actually trained at.
- The saved config keeps the rate you entered.
- Resuming a run after switching it on or off moves the saved rates and weight decay to the new setting.

</details>

It does nothing, and the checkbox is greyed out with the reason, for:

- Automagic, Keel, Hull and Prodigy (they set their own rate).
- A full fine-tune, LoKr, OFT, BOFT, DeLoRA, PSOFT, HRA and the combined kinds.
- When alpha equals rank.

Never run on a real model here.

<details><summary>Details: Isolation, LoRA+ and how close it comes</summary>

- Under LoRA Isolation an Automagic or Keel pick trains with AdamW, so the scaling applies to that AdamW rate (the
  scaled rate is not held to the 1e-3 limit that picks AdamW's rate).
- LoRA+ multiplies the scaled rate as usual, and warm-up and schedules act on it.
- With Adam-type optimizers the scaling makes lora_up's updates match alpha = rank exactly, but lora_down starts from
  the same random values and so moves further relative to its start than it would at alpha = rank, and DoRA's magnitude
  vector is not scaled by alpha, so it gets the larger rate too.
- The result is close to a run at alpha = rank, not identical.

</details>

## Per-image loss watch and per-image learning rate

`loss_watch: true` records every image's loss normalised by the expected loss at its noise level (40 sigma buckets,
kernel-smoothed) and smooths the residual per image.

At each epoch boundary every image shown in the epoch gets a verdict relative to the cohort median:

- *easy*.
- *healthy*.
- *suspect* (hard, but still improving or not an outlier).
- *stuck* (an outlier that has stopped improving).
- *exhausted* (learned, flat).

An epoch is one pass through the images that train now. Each resolution and each repeat of an image counts (in a
resolution step-up the present resolution alone), and a dataset with a `samples` cap counts as that many. An image that
did not come up in the epoch keeps its verdict and its rate.

<details><summary>How epochs were counted before</summary>

Before, an epoch ended after as many samples as there are images. With several resolutions or repeats more than a
quarter of the images had then not come up. They were judged on their old numbers a second time, so they were throttled,
and excluded, too early. With one resolution and one repeat the verdicts are as before, until an image is excluded or
sampling weights (the curriculum) leave some out of an epoch. Checked on CPU only.

</details>

`per_image_lr: true` acts on the verdicts the way Fizgig's loss watch does: stuck images are throttled x0.5, then x0.25
(recovering one rung per epoch they are no longer stuck), exhausted ones ease to x0.6, the healthy cohort gets
`loss_watch_healthy_mult`.

<details><summary>The outlier rule (<code>loss_watch_high</code>, <code>loss_watch_fence</code>)</summary>

- An outlier is above `loss_watch_high` x the median and also above the median + `loss_watch_fence` (1.5) x the
  interquartile range of the dataset's residuals (with 4 images or more).
- Late in a run almost no image still improves by 3% an epoch, so without the fence every hard image ends up throttled.
- Fizgig replayed 39 real runs and found about a third of each dataset throttled, most of them images that kept getting
  easier at the full rate; it added the fence and stopped its throttle at x0.25 on 9 November 2026, and RulZ AI Trainer
  follows since 3.7.1 (before: no fence, and a third rung at x0.125).
- `loss_watch_fence: 0` is the old rule.

</details>

- With batch size 1 and no gradient accumulation this is a true per-image learning rate (the optimizer lr is scaled for
  that step); otherwise it becomes a per-sample loss weight.
- `loss_watch_exclude_after: N` benches an image that stays at the lowest throttle for N more epochs; exclusions are
  remembered in `<dataset>/.rulz_cache/excluded.json` and cleared by editing the image's caption. A later run leaves
  them out from its first epoch on (before, from its second).
- Training states keep the watch's records, so a resumed run goes on with them (see *What a resumed run keeps*).
- Output: `per_image_loss.jsonl` (every observation), `per_image_loss.json` (the table), a Monitor table and verdict
  badges on the Dataset tab.
- The per-image rate is not used with the self-tuning optimizers (`automagic3`, `automagic5`, `keel5`, `keel5_fb`,
  `keel3`, `keel3_fb`), whose step normalisation would absorb the per-image scaling; the watch then only observes.
- Verdicts need a few epochs to mean anything, so this suits typical character sets trained for thousands of steps.

## Run report (`run_report`)

A report of a training run, made from the files the run leaves in its job folder: a **summary picture** to look at or
pass on, and a longer **PDF**.

- **When a run ends:** `run_report: true` (Train tab > Saving & samples > *Run report when training ends*) writes both
  into `output/<job>/report/` as `<job>_report.png` and `<job>_report.pdf`. It takes about half a minute and never
  fails a run: if it cannot be written, the log says so and gives the command below.
- **For an earlier run:** on the **Previous Runs** tab, tick the runs and press **Make report**; the files are written
  to the run's job folder and downloaded. This needs the job folder to still hold that run's files (a later run with
  the same job name replaces them). From a terminal: `python -m rulztrainer.runreport output/<job>` (`--pdf` or
  `--image` for one of the two, `--out FOLDER` to write elsewhere).

<details><summary>What is in the picture and in the PDF</summary>

**The summary picture** shows:

- The settings, the time and the best score.
- The likeness scores over the run with the best checkpoint marked.
- The **probe renders at up to six points of the run**, the same seeds in every row, with the best checkpoint's row
  framed in gold and the top-scoring render of each row outlined, and each render's own score under it (*no body* where
  a full-body render lost its body).
- Examples of the dataset, drawn as training reads them (phone photos upright, transparent pictures on white).
- The training maps of the last capture (or the held-out sweeps, or the loss, whichever the run has).
- A short result list: the best checkpoint, lost framing, a rising copy score, near-duplicate photos, where the held-out
  photos peaked, a race's winner.

**The PDF** adds:

- Every setting that differs from the defaults.
- A table of every probe.
- The loss, the region sweeps table and the block audit.
- A race's configurations with who left when and why.
- **every probe step's renders** with their scores.
- 24 dataset images with three captions.
- The maps at the start, the middle and the end of the run.
- The saved files, and the log's warnings and errors.

</details>

A part whose files are missing is left out, so a run without probes or maps still gets a report. The pictures in it
are the run's own (dataset photos and probe renders); it is written next to the run and sent nowhere. Needs
matplotlib, which `requirements.txt` installs; an install from before 3.5.0 gets it with `pip install matplotlib`.

In a race the summary shows the winner's renders and the PDF every configuration's.

## Send to other RulZ apps (with the suite launcher)

With the RulZ AI Tools Suite launcher on this PC, apps hand things to each other.

- **Folders you receive.** When another app (for example RulZ Training Captioner) sends a folder here, a line "Folder
  sent from <app>: <path>" shows at the top of the page, in both the classic and the new UI, with **Use as dataset** and
  **Dismiss**.
  - **Use as dataset** adds the folder to your datasets and ticks it **in addition to** the datasets already ticked;
    your other settings do not change.
  - The first answer counts for every open page, and an unanswered line stays while a training runs.
  - Only a page open on this PC shows the folder; a page opened over the network or Tailscale never sees it.
  - If the folder is refused (the datasets folder itself, for example) the line stays so you can dismiss it.
- **A LoRA you send.** In the Files list, **Send to RulZ Render** (beside Copy to ComfyUI, one LoRA file, on this PC)
  does the same copy as Copy to ComfyUI (same folder, same question when a different file is already there), then asks
  the launcher to open the copy in RulZ Render.
  - It says "Asked the launcher to open this in RulZ Render".
  - It refuses, with what to do instead, an expert pair (it needs both files), the families Copy to ComfyUI warns about,
    a fine-tune delta file (extract a LoRA first) and a file that is not a LoRA.
  - Files of a vast.ai run must be downloaded first.

Nothing is moved, copied or started beyond what you clicked. Not available on a vast.ai instance. The format is in the
suite's `docs/send-to-contract.md`.

## Model card (publishing a LoRA)

On the **Previous Runs** tab, tick one run and press **Model card**. Pick one of the run's LoRA files, check the title,
repo file name, trigger word, description and licence, tick the sample images you want to publish (none are ticked:
they show the trained subject), and press **Write card**. It writes `output/<job>/card/`:

- `README.md`: a Hugging Face model card with its header (base model when it is a Hugging Face repo, licence, tags,
  trigger word, sample images) and the training settings; the likeness scores of that file's own step when you switch
  them on.
- `civitai.txt`: the fields Civitai's upload form asks for, to paste in.
- A copy of the LoRA under the repo file name, with its header cleaned: no job name, folders, prompts or other private
  settings. The tensors are unchanged.
- `images/sample_01.png` ...: the ticked renders, re-saved without the prompts and other text a PNG can carry.

Before writing and again before uploading, the card is checked for local paths, your user name, dataset folder names,
e-mail addresses and tokens; it is not written or uploaded while one is found. The job name is flagged too, and is
allowed only when you tick that you want it in the card. When no licence is chosen the card says the LoRA follows the
base model's licence; LTX LoRAs carry the LTX licence name, link and notice.

**Upload to Hugging Face** sends the card, the cleaned LoRA and the images to a repo you name (`user/name`), in one
commit, after a confirm that lists every file and shows whether the repo exists and is public. A new repo is private
unless you switch that off. It uses the token Hugging Face already has on this PC (`hf auth login`), or one you paste,
which is kept only while the dialog is open. Huggingface Manager can upload the same `card` folder too.

## Region watch (`region_watch`)

**First run on a real model in November 2026** (a Qwen-Image 2.1 fine-tune, 59 training pictures, 2000 steps). It added
no measurable time to a step and ranked the regions as the fixed-noise sweeps did (face first, background last), about 5
points lower.

Its numbers jump from epoch to epoch: the background-to-subject ratio was unusable before about step 900, and per
picture it agreed only moderately with the sweeps (correlation 0.47).

Take it as a free first look, and read the [sweeps](#region-sweeps-and-held-out-photos-experimental) before acting on
anything.

`region_watch: true` (Train tab, next to the loss watch) reports how far each part of the training pictures has been
learned: **face, hair, body skin, clothes and background**.

Every training step already has its picture's error per 16 px cell; the watch splits that by the picture's parts map
(MediaPipe's multiclass selfie segmenter, run once per picture before training and cached with the region maps), so it
costs no extra model calls and changes nothing about training.

The loss is read before any region weighting.

Once an epoch the log, the Monitor and `region_watch.jsonl` get the list below. This watch's epoch is one sample per
picture and resolution: a dataset's repeats are not counted, so with 3 repeats it ends three times per pass through the
dataset.

- **Learned per region.** The region's loss over a frozen baseline of the run's own start (the mean loss per noise level
  over the first epoch, or the first 64 samples of a smaller set), averaged over the epoch's pictures.
  - `face 37%` means 37% of the face's starting error is gone.
  - It reads a few points low, because the model already learns during the baseline epoch.
  - A face well ahead of the background is the healthy pattern; the background catching up is the set being memorised.
- **Contrast per picture** (the Monitor's table, lowest first). That picture's background (or clothes) loss against its
  subject's (face, hair and skin together) in the same step, relative to the picture's own first three readings.
  - `1.00` is as at the start; under 1, this picture's background is being learned faster than its subject.
  - One training sample per picture per epoch at a random noise level is a noisy reading, smoothed over about five
    epochs: read it as a trend.

Not read:

- A region under 2 cells in a picture (the face of a small full-body shot may be).
- A sample whose caption was dropped.
- LoRA Isolation's side-by-side pairs.

A resumed run reads its saved state back (`region_watch.json`); without one it takes a new baseline, says so, and counts
from the resume.

Needs MediaPipe, as body likeness does: without it the watch turns itself off with one log line and training goes on.
Not in a configuration race.

<details><summary>Where the idea comes from</summary>

Where it comes from: offline, the same split of the training maps of four Qwen-Image 2.1 runs showed
([test results](docs/experimental-test-results.md#qwen-image-21-optimizers-and-oft)):

- The face was learned about three times as fast as the background at step 1000, in every run.
- The gap closed by step 2000.
- The run that fit its set hardest removed 44% of the background's error.

Those were fixed-noise maps of three pictures.

The watch reads every picture from the training steps instead, so its numbers will not match them.

</details>

## Region class weights and region steering (experimental)

**First measured in November 2026, one run each, and neither helped.** The test was a Qwen-Image 2.1 fine-tune with 59
training pictures and 3 held out, 2000 steps, against the same run without them, read with the
[sweeps](#region-sweeps-and-held-out-photos-experimental):

<details><summary>The three results in detail</summary>

- **Class weights** `face=3, hair=1.5, skin=1.5, clothes=0.5, background=0.3` did what they say on the training pictures
  (face learned 47% against 30%, background 9% against 15%) and made the result worse on the held-out photos.
  - The face ended at 7% against 12%, the gap between training and held-out pictures at 22 points against 16, and the
    full-body probe lost its framing 200 steps sooner.
  - Likeness on the probes was level. The heavier face weight memorised the training faces faster.
  - Turning only the background down (`background=0.3`, the face left at 1) was worse too, in a milder form: what is
    taken from the background goes to the person, the training faces were fitted further (37% against 29 to 30%), the
    held-out subject ended at 4.7% against 5.8 to 6.7%, and the framing went sooner.
- **Region steering** at its defaults left every reading within about half a point of the plain run.
  - It was gentle (clothes turned down on 49 of 59 pictures, typically to 0.82; background on 34, typically to 0.91),
    and a region's loss follows its own weight only weakly.
  - Read from the training steps, the cap rule switched on and off through its first four epochs;
    `region_steer_signal: sweep` steadied it.
  - Four seeds of the plain run differ from each other by as much, so this is no effect; both fixed weights lie well
    outside that spread.
- **The per-picture rules** had nothing to act on: no picture came near the 0.7 threshold.

</details>

No benefit is claimed for either, and the defaults are uncalibrated. Both use the parts maps of the
[region watch](#region-watch-region_watch) (MediaPipe), are off by default, and refuse `hull_regions: parts`.

**`region_class_weights`** is the plain one: a fixed loss weight per region for the whole run, such as
`face=3, hair=1.5, skin=1.5, clothes=0.5, background=0.3`.

A region left out stays at 1, `0` masks one out, and the weights are rescaled to mean 1 per picture. It is applied from
the parts map at each step.

It is one setting for the whole run: a race row cannot change it (a race applies the run's value to every row), so
compare it with a run without it.

Not together with `region_weights` (the face box / silhouette weighting of the identity recipe): they are two fixed
weightings of the same loss.

**`region_steer: true`** lets the region watch (turned on with it) move loss weights once an epoch. Each rule has its
own setting and is off at 0:

| Setting | Default | Rule |
| --- | --- | --- |
| `region_steer_cap` | 0.6 | All pictures together: a steered region's learned share may be at most this x the subject's (face, hair and skin). Past it the region is turned down in every picture, further where its contrast is lower. |
| `region_steer_ahead` | 0.7 | One picture at a time: its region is turned down when its contrast is under this x the median picture's, whatever the cohort does. It reads one noisy training sample per picture per epoch. |
| `region_steer_boost` | 0 (never raise) | All pictures together: a face, hair or skin lagging the subject as a whole by more than a tenth is raised, up to this weight (1.5, say). Off by default: a region that stays hard is often a bad picture. |
| `region_steer_prior` | 0 | While the background is past its cap, its prediction is also pulled towards the base model's, with up to this weight. Needs the cap rule and the background among the steered regions; one more forward pass a step while it acts; not for a fine-tune. |
| `region_steer_holdout` | 0 | Needs [held-out photos](#region-sweeps-and-held-out-photos-experimental): a region memorised on the training pictures is turned down in every picture. |
| `region_steer_subject_ahead` | 0 | Needs [sweeps](#region-sweeps-and-held-out-photos-experimental) of the training pictures. One picture at a time: its face, hair or skin is turned down in that picture when the sweeps show it with less than this x the median picture's error left (0.7, say). |

And the limits they share:

| Setting | Default | |
| --- | --- | --- |
| `region_steer_regions` | `background,clothes` | What the cap and ahead rules may turn down: `background`, `clothes` or both. The face, hair and skin are turned down only by the two rules made for them, `region_steer_holdout` and `region_steer_subject_ahead`. |
| `region_steer_min` | 0.3 | A region's lowest weight. 0 lets steering mask a region out of a picture: the model is then free to do anything there. |
| `region_steer_step` | 0.2 | The most a weight moves per epoch, as a share of itself; back up half as fast. |
| `region_steer_strength` | 1.0 | How hard a rule pulls: the weight aimed for is (share within the limit) ^ (2 x this). |
| `region_steer_signal` | `steps` | What the per-picture rules read: the training steps' own contrast, or `sweep`, the [fixed-noise sweeps'](#region-sweeps-and-held-out-photos-experimental). |

<details><summary>How it acts</summary>

- The weight of each region of each picture is 1 until a rule says otherwise, moves a step an epoch towards its target
  and returns when the cause is gone.
- The weights are rescaled to mean 1 per picture, so what is taken from the background goes to the rest of that picture.
- With `region_weights` on, the two are multiplied and rescaled again.
- The watch keeps reading the unweighted loss, so its numbers stay comparable.
- Steering waits until the subject has learned 5% and is off in a configuration race.
- After a resume without a saved `region_watch.json` it stays off for that run (its baseline would be an already trained
  model's) while the watch observes.
- The Monitor's Region watch table shows each picture's steered weights, and the log line says how many pictures are
  turned down.

</details>

What to compare it against: the same run with `region_class_weights`, and the same run with neither. Runs with the
same settings and seed have differed by up to 15 points here, so one run of each shows little.

## Element boost (experimental, off by default)

After Fizgig's Element boost. Early in the run the chosen areas of each picture count `element_boost_weight` times as
much in the loss.

The boost comes in stretches (several boosted ones, then a normal one) and ends at a limit; the rest of the run trains
as normal.

Set `element_boost: true` (WebUI: Train tab, next to the region class weights). It is off in every existing config.

| Setting | Default | Meaning |
| --- | --- | --- |
| `element_boost_weight` | 9 | the boosted areas' loss weight (Fizgig's 9); each picture's weights are then rescaled to mean 1, so the loss scale is unchanged |
| `element_boost_areas` | `face,hair` | any of `face`, `hair`, `skin` (the parts parser's face skin, hair and body skin) |
| `element_boost_cycle_on` / `_off` | 3 / 1 | boosted stretches in a row, then normal ones (`_off: 0` = boosted until the limit) |
| `element_boost_until_epochs` / `_steps` | 12 / 600 | the boost ends after this epoch or step, whichever comes first (0 = no limit) |

<details><summary>How long a stretch is</summary>

With a limit, a stretch is the limit cut into 12 equal blocks of steps (never longer than an epoch): 50 steps each at
the defaults on a 62 picture set, so the boost runs 150 steps, rests 50, runs 150, rests 50, and ends at step 600.

With no limit a stretch is an epoch. The schedule is worked out from the completed step count alone, so a resumed run
carries on where it was.

The log has one line when the boost turns on, off or ends.

</details>

What it leaves alone:

- Regularisation pictures (`reg_dir`).
- LoRA Isolation's side-by-side pairs.
- A picture in which no face was found.
- Clips.

It needs the parts maps (MediaPipe, built once, as for the region watch); if the parser cannot start the boost is off
for the run and the log says so.

It is refused together with `region_weights`, `region_class_weights`, `region_steer`, Hull's `hull_regions: parts` and a
`race_parallel` race; a configuration race can set it per row.

Only pictures in buckets of 0.75 MP or more are boosted, as in Fizgig (a small face is a patch or two wide below that,
and boosting it teaches pixelation): a run mixing 0.25, 0.5, 0.75 and 1 MP boosts only its 0.75 and 1 MP batches. If no
training size reaches 0.75 MP the start check warns that the boost will never act.

<details><summary>How it counts steps, epochs and size</summary>

- Like Fizgig, the schedule counts batches (its `global_step`, 0 at the first), not optimizer steps, and each batch has
  its own place in it: with gradient accumulation 4 the 600 step limit is 150 optimizer steps.
- An epoch is the number of batches the first stage's queue emits (a size bucket's last batch can be partial), counted
  once at the start of the run and worked out again the same way on a resume; nothing is stored.
- The size gate measures the bucket's width x height against 750,000 pixels (Fizgig's megapixel is 1e6 pixels; this
  app's 0.75 MP setting is 0.79e6 pixels).

</details>

Differences from Fizgig: it boosts the largest detected face's soft oval (its "head" is that oval grown over the hair);
this boosts the parser's classes of every person in the picture.

**Not tested on a real run**: the schedule, the map and the refusals have unit tests (`tests/test_elementboost.py`),
nothing has trained with it.

## Region sweeps and held-out photos (experimental)

Sweeps pause training for a few seconds each; with `sweep_async` (3.43.0, never run on real GPUs) they run on the second GPU while training goes on and act up to one interval late, see [More jobs on the second GPU](#more-jobs-on-the-second-gpu-sample_async-maps_async-sweep_async-since-3430).

**Measured in November 2026** on a Qwen-Image 2.1 fine-tune: four 2000-step runs, 59 training pictures, 3 held out. A
sweep of all 62 pictures took 24 seconds on an RTX 5090.

<details><summary>What the November 2026 runs showed</summary>

- **A much quieter reading than the probes.** Three runs that were still training alike read 8.5, 8.4 and 8.2% on the
  held-out subject at their first sweep; their combined probe scores at that point were 41.9, 31.5 and 38.3.
  - Four seeds of the plain run agreed within a standard deviation of 0.2 to 0.7 points on the held-out subject at every
    sweep, and all four peaked at steps 708 to 944; their combined probe scores at step 1000 ranged from 47.6 to 63.9.
- **The held-out photos showed when learning the person stopped.** The held-out subject reached 8.5% by the first sweep
  (step 236), peaked at 9.0% at step 944 and fell to 5.8% by step 2000, while the training pictures kept improving (9%
  to 21%).
  - FaceNet on the probes peaked in the same stretch.
  - The combined likeness score chose step 1400 instead, on a body score that by then came from 2 of 8 renders, so
    `holdout_track_best` kept an earlier checkpoint than the likeness best: compare the two by eye.
- **Half the learning rate held the level.** At lr 5e-5 the held-out subject peaked later (step 1180), at the same
  height, and still read 8.2% at step 2000, where the four seeds at 1e-4 had fallen to 5.8 to 6.7%.
  - The gap ended at 8 points against 14 to 16, and the probes' face scores were no lower.
  - One run.
- **A best checkpoint on a probe that has lost its body renders is common.** In 8 of 9 runs the likeness best was set at
  a probe where at least half the full-body renders showed no body.
  - See `likeness_best_min_kept` under [the prompt check](#probe-prompt-presets-and-the-prompt-check).
  - Since 3.4.0 the body score counts the lost renders as zero (`likeness_framing`), which moves those bests back.
- **`region_steer_holdout` cancelled itself.** Every part overfitted together, so the rule turned all five down by about
  the same amount (0.78 to 0.87), and with weights rescaled to mean 1 per picture that changes almost nothing.
  - The run ended where the plain one did.
- **A held-out photo can have a near-duplicate in the training set**, which flatters its reading: compare the held-out
  names in the log with the start-up near-duplicate list.

One run per setting and three held-out photos: take the sizes as indications. The table is in
[docs/experimental-test-results.md](docs/experimental-test-results.md).

</details>

The region watch reads each picture once an epoch from its own training step, at a random noise level: free, but noisy.

A **sweep** runs the model again on a picture at three fixed noise levels (0.25, 0.5, 0.75) with fixed noise, so between
two sweeps only the weights change and a picture's learned share is measured against its own first sweep.

| Setting | Default | |
| --- | --- | --- |
| `region_sweep_every` | 0 (off) | Epochs between sweeps of the training pictures (steps with `region_sweep_every_unit: steps`). With `holdout_images` a sweep runs every epoch unless this says otherwise. |
| `region_sweep_pictures` | 0 | Training pictures per sweep: 0 = all, K = K in turn, -1 = none (the held-out photos only). The first sweep always takes all of them. |
| `holdout_images` | 0 | Photos kept out of training (with every crop made from them) and swept every time. |
| `holdout_percent` | 0 (off) | Hold out a share of the photos instead of a fixed number: N% of the set, at least 10 photos and at most a fifth (0 to 20). Not together with `holdout_images`. |
| `holdout_track_best` | off | Saves `<job>_holdout_best.safetensors` at each new best of the held-out subject score (face, hair and skin together). |
| `holdout_patience` | 0 (never) | Stops training after this many sweeps without the held-out subject score rising more than 0.5 points (counted from its last such rise, so a slow creep does not stop the run). The best checkpoint and the chart's "best" marker follow every rise. |
| `region_steer_signal` | `steps` | With region steering: `sweep` makes the per-picture rules read the sweeps' contrast, not the training steps'. |
| `region_steer_holdout` | 0 (off) | With region steering and held-out photos: a region learned this much further on the training pictures than on the held-out ones, and no better on those for two sweeps, is turned down in every picture. It may turn the face, hair or skin down. |
| `region_steer_subject_ahead` | 0 (off) | With region steering and sweeps of the training pictures: a picture's face, hair or skin with less than this x the median picture's error left is turned down in that picture alone. The training steps have no clean reading of one picture's subject; the sweeps do. Needs at least 4 swept pictures with that region. |

**Cost.** The three noise levels of a picture are batched, as are pictures of the same size and text length.

<details><summary>What the cost depends on</summary>

- The time saved depends on the model: most when a batch-1 forward is held up by the CPU or block swap, least when the
  GPU is already busy at batch 1.
- Pictures and their fixed noise are kept in memory between sweeps, up to 4 GiB.
- Readings at another batch size can differ very slightly with bf16 kernels; a batch size reduced after a GPU memory
  error stays reduced for the rest of the run.

</details>

**Held-out photos** are picked by file name, evenly through the set, so the same set always holds out the same ones.

- **A resumed run keeps them** when photos were added, removed or repaired in between: the training state names them.
  Before, one photo more or fewer moved the pick, and some of the photos held out from then on had been trained on.
  - One that is no longer in the dataset is not replaced, since every other photo has been trained on. The log says so.
  - Another number in `holdout_images` or `holdout_percent` still counts. Lower, some of them train from then on.
    Higher, photos that were trained on join them, and the log warns that the score then reads better than it should.
  - A training state from an older version does not name them, so they are picked again from the set as it is now. The
    log warns when the run's last sweep had held out others.
- A set needs at least 10 photos and at most a fifth may be held out. What the model learns on photos it never trained
  on, it has learned of the subject and not of those photos.
- The log line gives the learned share per region for the training pictures and the held-out ones, and the subject's gap
  between them.
- With two or three held-out photos the score rests on very few pictures.
- A held-out photo that nearly matches a training photo (the near-duplicate check names such pairs before training) is
  not unseen.

**The new UI's Overview** has a **Held-out identity** tile (since 5.24.0) when a run holds photos out: the subject's
score on them at the last sweep, with the best and its step.

**Monitor → Details** shows the held-out photos as thumbnails under the held-out charts, each with its file name and its
own score.

- It shows how much of that photo's starting error (subject: face, hair and skin) is gone at its last sweep, or "not
  swept yet".
- Click one to see it large.
- A run on a rented machine finds its photos here by file name in the run's dataset folders; a photo not on this PC
  shows a placeholder with its name and score.

Like the training maps, a sweep changes nothing about training (no gradients, eval mode and back, the RNG restored, the
weight average used).

- A failed sweep turns the sweeps off for the rest of the run (in a race: of that configuration).
- They are measured against a first sweep at one resolution, so not with `resolution_step_up`, unless `step_up_holdout`
  (4.141.0) has the step-up follow the held-out photos: the sweeps then read at the highest resolution throughout.
- A resumed run reads `region_sweep.json` back; without one its first sweep is of the already trained model and the log
  says so.
- A resume from an older step drops the sweeps after that step, with the best score and the patience they counted. The
  log says how many. If every saved sweep is later, the sweeps start again. The region watch does the same with its
  epochs, readings and steering weights. Their `.jsonl` files lose the later lines when the first new one is written.
- Output: `region_sweep.jsonl` (one line per sweep), the Monitor's Region watch section (a sweep line, and the sweeps'
  contrast beside the training steps' in the table).

**In a configuration race** (see [Configuration race](#configuration-race-race)) the same settings work, in both race
modes (the configurations in turn, and `race_parallel`), as a report only.

The same photos are held out of every configuration.

Nothing the sweeps read stops or steers anything.

<details><summary>How the race's sweeps run</summary>

- Each configuration has its own sweep: a first sweep of that configuration before it trains (at its own step 0), then
  every `region_sweep_every` of its own epochs on its own step count, and one at its last step, each measured against
  its own first sweep.
- In turns, a sweep runs while its configuration is swapped in.
- With `race_parallel` the configuration's weight average is loaded into the first GPU's model copy, as for its probe,
  and swept there while the other lanes wait.
- The log gives the cost at the start (configurations x pictures).
- `holdout_patience` and `holdout_track_best` are off in a race (one log line says so when they are set).
- They stay off for the winner that trains on alone, whose sweeps go on in its own files, and region watch and region
  steering stay off in a race.
- `sweep_async` and `sweep_split` do not apply: race sweeps run on the training GPU (one log line).
- A race cannot resume, so every configuration's sweeps start fresh.

</details>

<details><summary>The files and the status key</summary>

- Output per configuration `i` (its position in `race_configs`, from 0): `region_sweep.race<i>.json` and
  `region_sweep.race<i>.jsonl`, with the sweep's usual rows plus `config` (its name) and `index`; the plain
  `region_sweep.*` files are not written.
- `status.json` has `region_sweep_race.configs`, one entry per configuration that has swept: the latest row, its `line`
  and `history`, and `dropped` or `finished` once it has left.
- A configuration that is dropped keeps its files and its entry.

</details>

**The sweep charts** (Monitor, Details view, Region watch section; one chart in 3.6.0, split up in 3.6.1) draw every
sweep of the run against the step.

<details><summary>What each chart shows</summary>

- **The gap chart** on top: per region, how many points further it has been learned on the training pictures than on the
  held-out photos, one line per region, the subject (face, hair and skin together) thicker. A line that keeps rising is
  that region being memorised rather than learned. It needs held-out photos and sweeps of the training pictures.
- Under it each region has **its own chart**: the share of its starting error that is gone, in percent, on the training
  pictures (the region's colour) and on the held-out photos (grey, dashed), with a pin on the held-out subject's best
  sweep.
- In a race, a section of its own, **Held-out subject scores**, compares the configurations on the held-out photos only:
  one line per configuration with its held-out subject score at every sweep (from the first one), each in its own
  colour, the dropped ones too. It is in the Monitor's Details view, in a vast.ai run's details and in the new UI's
  Charts.

A click on a name in a legend hides or shows its line.

The charts need no new setting: they appear with a run's second sweep, and for a run with sweeps but no region watch the
section shows the charts without the per-picture table.

</details>

## Block audit (`block_audit_every`, experimental)

**Untested on a real model**: unit-tested only, never run on a GPU. It answers one question: which blocks carry the
likeness?

Every N probes, after the normal probe has been scored, the likeness prompts render again once per **block group** with
that group's LoRA switched off (its layers run as the frozen model), at the probe's own seeds, so every score is paired
with the same seed at full strength.

<details><summary>What a group's credit is</summary>

- A group's **credit** is the probe's score less the score without the group: what it adds at this point of the run.
- It is in raw points for the face, the body and the gold face (and on the normalized scale as well).
- It also counts how many more renders leave the frame their prompt asks for (the prompt check) when it is off.

</details>

| Setting | Default | |
| --- | --- | --- |
| `block_audit_every` | 0 (off) | Audit after every Nth probe (the step-0 baseline is not counted). Needs `probe_every` and `face_refs` / `body_refs`. |
| `block_audit_groups` | 6 | The trained blocks cut into this many contiguous groups of near-equal size (2 to 16); layers in no block (embedders, final layers) form one more group, `other`. |
| `block_audit_seeds` | 0 | Seeds per ablated render, the first of the probe's seeds; 0 = as many as the probe. More than `probe_seeds` adds nothing. |

**Report only.** It changes nothing about training: no learning-rate change, no freezing, and the audit renders feed
neither the likeness controller, the best checkpoint, Keel's probe-gated lookahead nor the patience. A failure turns the
audits off for the rest of the run and training goes on.

**Cost.** Groups x seeds x (face + body) extra renders per audit, logged at the start (6 groups, 2 seeds, both
probes: 24 renders). The images go to `probes/` as `..._audit-g1-s000600_face_0.png`; they are not probe images, so
the Monitor's probe gallery and the run report's probe pictures leave them out.

**Where it is shown.** One log line per audit (`Block audit at step 600: g1 blocks 0-9 face +4.1±1.2 body +0.3 | ...`,
mean ± standard deviation of the paired seeds).

- The Monitor's Region watch section.
- `block_audit.jsonl` (one line per audit).
- `block_audit.json` (the state, read back on a resume).
- A **Block audit** page in the run report: a group x audit table of the face and body credit, and the Spearman rank
  correlation of the groups' credits between consecutive audits (near 1 the groups keep their order, near 0 it is
  noise).

**Not available** with:

- A race.
- `probe_async` (it scores weights up to `probe_every` steps old, which the audit's renders could not be paired with).
- A full fine-tune.
- `noise_files` or `soup_files`.
- `compile_model: true` (a compiled block guards on each layer's multiplier; with `auto` the compile turns itself off
  for the run).

With `sample_model_path` the groups are switched off on the sampling model's copy of the LoRA; the sampling model is
swapped in again for the audit.

Two or three seeds make a credit a rough number: read the ranking over several audits, not one.

## Training maps (`training_maps`)

With `maps_async` (3.43.0, never run on real GPUs) the captures run on the second GPU while training goes on, see [More jobs on the second GPU](#more-jobs-on-the-second-gpu-sample_async-maps_async-sweep_async-since-3430).

Heatmaps over a few training pictures that show where training is going right or wrong, capture by capture. A
port of [Fizgig's training maps](https://github.com/shootthesound/Fizgig/blob/master/docs/TRAINING_MAPS.md)
(Apache-2.0). They only observe: nothing about training changes with them on.

Turn on **Training maps** (Train, *Previews and saving*; in the classic UI the Likeness section; or
`training_maps: true`).

- `training_maps_images` pictures (3 by default; at least one per dataset, plus one of LoRA Isolation's side-by-side
  pairs when the run has them, always the same ones for the same dataset).
- They are checked before training and then every `training_maps_every` steps (0, the default: one epoch's worth of
  steps; `training_maps_every_unit: epochs` counts epochs), and at the last step.
- Each picture is checked at three noise levels (sigma 0.25 detail, 0.5, 0.75 layout) with the same fixed noise every
  time, so between captures only the LoRA changes.
- Each capture runs 2 forwards per picture and level (the trigger map rides on the first; one before training, with
  nothing to compare yet): a few seconds.

The **Training maps** tab shows them over the picture as training saw it (the bucket crop):

| Map | Shows |
| --- | --- |
| Learned since the start | Green where the model got better than at the first capture, magenta where it got worse. Read this one first. |
| Not learned yet | Where the prediction still misses (red most, then yellow, then blue). Fine detail always looks warmer. |
| Where the LoRA acts | How much the LoRA changes the prediction (the same prediction with the LoRA switched off). |
| Where the LoRA acts without the trigger word | With `training_maps_trigger_off`: the same, with the trigger word taken out of the caption. |
| Trigger word | The trigger word's share of each area's attention over the caption, averaged over heads and every block, coloured from the quietest area up. With several trigger words in a caption, each word on its own too. |

Pick the picture, the map, the noise level (All levels is the mean of the three) and the capture; Play steps
through the captures. Each map keeps one colour scale across all captures so they compare.

<details><summary>How *Learned since the start* can be measured</summary>

**Learned, measured as** (shown with *Learned since the start*; after Fizgig's viewer of 10 November 2026):

| Choice | Shows |
| --- | --- |
| Amount (the default) | The error gone since the first capture. The part that learned most sets the scale, so a part with little to learn stays pale even when it is nearly done. |
| Share of its own start | The error gone as a share of that part's own starting error: how far along each part is, whatever it started at. Taken per noise level against that level's own start, then averaged. A nearly clean part's start is floored at the picture's 10th percentile, so its share is not noise over almost nothing. |
| Share, same scale for every run | The same share on one fixed scale: full colour is half of the starting error gone (or come back). Two runs' maps, or two epochs, compare by eye. |

On the first real run with maps (Krea 2, 2,000 steps) the amount left a plain sweater and the background nearly blank,
while the share showed them learned about as far as the face.

The fixed scale's top is 50%, not Fizgig's 20%: on that run the median part was 20% along at the last step (half the
picture would have been at full colour), and 2% of it was past 50%.

</details>

<details><summary>Why the trigger-word map counts from its quietest area up</summary>

**The trigger-word map counts from its quietest area up** (the 2nd percentile of its lowest capture, as Fizgig's since 9
November 2026).

- A new word's attention is spread almost evenly on some models and with long captions.
- On the same Krea 2 run every part of a picture gave the trigger between 0.06 and 0.22 of its attention, so counted
  from zero the whole picture was one colour.
- The map now shows where the word gets more attention than elsewhere; it no longer shows how much it gets in all
  (`maps.jsonl` keeps the stored shares).

</details>

How to read them:

- a face that stays warm on *Not learned yet* while the rest cools: likeness is slow; check the face is large enough
  in the photos;
- *Where the LoRA acts* spreading onto a recurring background, jacket or prop: the LoRA learns that too; vary it,
  caption it or use the region-weighted loss;
- magenta after green on *Learned since the start*: the LoRA is overwriting something it had right; an earlier save
  may be better;
- *Trigger word* centred on something other than the subject (a logo, a watermark, an object): the trigger is tied
  to that.

**The trigger-off pass (`training_maps_trigger_off`).** Each map picture is also run with the trigger word taken out of
its caption (whole words, any case; the caption is otherwise the same), with the LoRA on and off.

**In its first real run** (a Qwen-Image 2.1 fine-tune, long captions that describe the person) **the bleed stayed at
0.98-0.99 at every noise level from start to finish and told nothing:** with the person described in the caption and
visible in the noisy picture, taking the trigger word out changes almost nothing.

Expect it to mean something only with short captions.

<details><summary>What the bleed number means and what it costs</summary>

- *Where the LoRA acts without the trigger word* shows what the LoRA changes when it was not asked for, and the log
  gives one number per capture, the **bleed**: the mean of that map over the mean of *Where the LoRA acts* (`bleed` in
  `maps.jsonl`).
- Near 0, the LoRA is tied to its trigger word; near 1, it acts the same whatever the caption says, which is how a LoRA
  ends up changing every person the model draws.
- It costs two more forward passes per picture and noise level, and the trigger-free captions are encoded with the other
  texts before training.
- A picture whose caption has no trigger word has no such map, and neither has a fine-tune.

</details>

<details><summary>Technical details and output files</summary>

- The maps use the weight average (`lora_ema`) as samples and probes do, run without gradients in eval mode with the RNG
  put back, and with compiled blocks run eagerly.
- RulZ AI Trainer's trigger map normalises over the caption's tokens (`attn_localize`'s own measure), Fizgig's over
  every token, so their values differ.
- A full fine-tune has no *Where the LoRA acts* map (no adapter to switch off); a configuration race has no maps.
- A failed capture turns the maps off for the rest of the run and training goes on.
- Output, in the job folder: `training_maps/probes.json`, `training_maps/probe_<n>.jpg` and `training_maps/maps.jsonl`
  (one line per capture).

</details>

<details><summary>Measured on two real runs</summary>

**Measured on two real runs**, both a LoRA rank 32 at 0.25 MP with `torch.compile` on, one RTX 5090, a set of 62
photos, 2000 steps and 34 captures of 3 pictures:

| | Krea 2 Raw int8, short captions | Qwen-Image 2.1 int8, long captions naming the clothing |
| --- | --- | --- |
| Time per capture | about 2.2 s (4.5 s the first) | about 2.5 s (4.5 s the first) |
| Share of training time at one capture per epoch | about 6% | about 9% |
| Memory beyond training's own peak | none seen | none seen |
| Recompiles of the compiled blocks | 0 | 0 |
| `maps.jsonl` | 7.9 MB | 8.2 MB |
| Loss over the watched pictures by step 2000 | down about 20% | down about 15% |

On both, *Where the LoRA acts* grew from the face and hair outwards.

- On Krea 2 with short captions the *Trigger word* map sat on the clothing more than on the face from the first epoch to
  the last, and the full-body probes' clothes moved towards the set's dark tops.
- On Qwen-Image 2.1 with long captions it sat on no one part and was much weaker (a single word among about 60 caption
  tokens takes a smaller share of the attention), so its values do not compare across caption lengths or models; read
  where it points within one run.

Not yet run on FIBO 2.0, MiniMax H3, FLUX or a fine-tune.

</details>

## Muon (`optimizer: muon`)

Muon steps each weight matrix as a whole: its momentum is replaced by the nearest orthogonal matrix (five Newton-Schulz
iterations in bf16), so every direction of the update gets about the same step and fine detail does not wait behind the
broad shapes.

The update is PyTorch's `torch.optim.Muon` with momentum 0.95, Nesterov and decoupled weight decay (`weight_decay`), and
Moonshot's `match_rms_adamw` step size, so the update's RMS is about AdamW's and **AdamW's learning rates apply as they
are** (1e-4 for a LoRA).

[Fizgig](https://github.com/shootthesound/Fizgig) trains every picture model's LoRA presets on these settings since 6
Nov 2026.

- **Evidence.** Fizgig measured Muon level with AdamW on likeness (Qwen-Image 2.1, rank 8, 20 epochs) and moved its
  presets to it for sharper fine detail by eye (skin, hair, fabric).
  - Against it, PoLoRA found Muon on LoRA factors does not beat Adam on language models
    ([keel-optimizer.md](docs/keel-optimizer.md)).
  - Measured here once, on Qwen-Image 2.1 with a rank-32 LoRA: level with adamw8bit on every likeness score at about
    twice the time per step ([test results](docs/experimental-test-results.md#qwen-image-21-optimizers-and-oft)), so the
    Wizard keeps recommending adamw8bit for most characters.
- **Memory.** One fp32 momentum per weight: less than `adamw`, a little more than `adamw8bit`.
  - Matrices of the same shape are orthogonalized together in batched multiplies (a LoRA's hundreds of small matrices
    one at a time made the optimizer step the slow part), at most `2^26` numbers at a time, so a full fine-tune's large
    matrices go a few at a time.
- **Every adapter.** LoRA and LoKr factors are matrices.
  - OFT's rotation blocks (and BOFT's, [stages, blocks, b, b], marked as a stack of b x b matrices on the parameter) are
    orthogonalized one block at a time.
  - PSOFT's r x r rotation is one matrix and its scale vectors are treated like DoRA's magnitudes.
  - DoRA's magnitude vectors take their momentum scaled to the RMS a matrix gets (0.2 x lr).
  - LoRA+ keeps its meaning (`lora_up` steps `lora_plus_ratio` times further), the schedule, warm-up and per-image
    learning rate apply as with AdamW.
  - A full fine-tune can use it too (untested there; Fizgig keeps Adafactor for fine-tunes).
- **Resume.** The state is one `momentum_buffer` per weight, as in `torch.optim.Muon`; a state of another optimizer is
  refused with a message.
- **Embedders and the final layer.** Muon's authors, Moonshot and OneTrainer keep the layers outside the blocks (image /
  timestep embedders, the timestep modulation, the text projection, the final layer) on AdamW.
  - RulZ AI Trainer only trains them when `lora_targets` names `embed`, `modulation` or `text_in`, and then
    orthogonalizes them like the rest, with a warning in the log: race it against the same run without them if they
    matter.

**NorMuon (`optimizer: normuon`, experimental, untested).** Muon's orthogonalized update still gives some rows of a
matrix far bigger steps than others. NorMuon (Li et al. 2025) evens them out.

Never run in a real training here: race `normuon` against `muon` and `adamw8bit` before relying on it.

<details><summary>How it works and what it costs</summary>

- It keeps a running mean of each row's squared update (beta2 0.95), divides the rows by its square root and scales each
  matrix back to the size it had, so the step size stays Muon's.
- The rows run along the longer side (as in modded-nanogpt: an orthogonalized matrix's short side is already even), so a
  LoRA's `lora_down` is evened out per input feature and `lora_up` per output channel; a square OFT block stays about as
  it was.
- OneTrainer's Muon has it on by default.
- Costs one more fp32 number per row next to the momentum.

</details>

**CAME (`optimizer: came`, for LoRA, LoKr, OFT and DeLoRA; not yet tested on a real model in RulZ AI Trainer).**

**The rate.** Its steps grow where the update holds steady, and on Fizgig's test they ran 4 to 30 times larger than
AdamW's at the same rate on a LoRA-shaped toy, so an AdamW-sized rate can overtrain: Fizgig uses 5e-5, and RulZ AI
Trainer warns above 1e-4.

A full fine-tune refuses it (use `adafactor`). The Wizard picks it at 5e-5 for a style on most models (see *A style
trains on CAME at 5e-5* above), not for a character. Race it against `adamw8bit` before relying on it.

<details><summary>How it works, memory and source</summary>

- CAME (Luo et al. 2023, "Confidence-guided Adaptive Memory Efficient Optimization") is Adafactor's factored second
  moment plus a first moment, with each step scaled down where that first moment disagrees with the current update (the
  "confidence").
- It keeps one fp32 number per weight and small row and column statistics, so its state is about Muon's (4 bytes per
  weight in the memory plan).
- It takes the learning rate as set, so the scheduler, warm-up and LoRA+ drive it as they drive AdamW.
- Source: the official implementation (github.com/yangluo7/CAME, MIT, copied unchanged into
  `rulztrainer/optimizers/came.py`).

</details>

### Prodigy + Schedule-Free (`optimizer: prodigyplus`)

Prodigy (since 4.63.0) finds its own learning rate, and Schedule-Free replaces the schedule with an average of the
weights, so `learning_rate` is 1.0 (a multiplier on the rate it finds; the box is locked) and the schedule and warm-up
are ignored.

Saves, samples, probes, maps and sweeps all use the averaged weights; training goes on with its own, and the resume
state keeps those.

The Wizard never picks it, and **it has not run on a real model here yet**.

Refused with it: the weight average (`lora_ema`), gradient clipping, races, a full fine-tune, `model_split`, per-picture
and likeness lr control, LoRA+ and OFT scaled rates, weight noise, the reward stage and fused backward.

<details><summary>Its options (<code>prodigyplus_args</code>) and source</summary>

- The options go in `prodigyplus_args` (space-separated `key=value`); the default is Fizgig's recipe
  `d0=1e-5 use_orthograd=True eps=None`, with weight decay from the Weight decay field.
- Bias correction is left out on purpose: Fizgig found it held the rate at its 1e-5 start through a whole 312-step Krea
  2 run; `use_bias_correction=True` puts it back.
- `orthograd_per_row=True` (4.155.0, opt-in) applies OrthoGrad to each row of a weight matrix on its own instead of to
  the whole tensor (adv_optm's per-row mode; 1D tensors stay whole), untested on a real run here.
- Source: prodigy-plus-schedule-free v2.0.1 (Apache-2.0), vendored from Fizgig into
  `rulztrainer/optimizers/prodigy_plus.py`.

</details>

## Self-tuning optimizers: Automagic 3 and 5 (`optimizer: automagic3 | automagic5`)

Both are ported from ai-toolkit (Ostris, MIT) and run unfused, so gradient clipping and accumulation still apply. The
learning rate you set is only the start: the optimizer nudges it every step within `automagic_min_lr` /
`automagic_max_lr`.

The LR schedule, warm-up, LoRA+ and the per-image learning rate do not apply (the late taper below lowers the rate at
the end of the run instead).

`automagic_groups: by_type` gives the text-side, attention, feed-forward and other layers their own rate (see the
identity levers below).

A layer whose first gradient comes late (sound layers in a set that also has silent clips, for example) starts at the
rate the layers it shares a rate with have reached (after ai-toolkit). Before, it started at `learning_rate` and stayed
that far from the others; Keel already did it this way. A run whose layers all train from step 1 keeps its numbers.

**Automagic 3**: every weight keeps the signs of its last `automagic_polarity_history` updates (1 bit each), and the
group's rate follows their pooled extremes-only vote: unanimous sign windows vote up, perfectly alternating ones vote
down.

Its update is clipped to the trust region `automagic_clip_threshold`.

<details><summary>Batched steps (since 4.163.0)</summary>

- The tensors of one shape step together as one batch, as Automagic 5's do (a LoRA's down and up factors of each size;
  tensors over a million elements keep their own step).
- Counted on CPU for a LoRA of 600 tensors, a step dispatches about 3 operations per tensor with `automagic3` and 6 with
  `keel3`, where it took about 50 and 55.
- In fp32 it is the per-tensor step exactly (weights, lr and sign windows checked equal); in bf16 only the random
  rounding draws differ.
- Not timed on a GPU here yet.

</details>

**Automagic 5** (since 4.159.0; ai-toolkit's version 5, since 4.170.0 as of 21 December 2026, which ai-toolkit marks
experimental and under active development): Adafactor's step with one strong direction kept from swamping the rest.

**The rate.** It is one per param group, or with *Separate rates by depth* one per vote pool.

It has not been raced here yet: race it against `automagic3` and `adamw8bit`.

<details><summary>How the step and the vote work</summary>

- **The step** is Adafactor's with each matrix's dominant gradient direction tracked by a power iteration and rotated
  out of the way first (a Householder reflection) and back after, so one strong direction cannot swamp the per-element
  scaling, and every tensor's step is normalised to unit RMS.
- **Vote pools:** the group's 1-D tensors, then its matrices
  (each its own pool when there are 6 or fewer, else early, middle and late chunks of depth).
- Each step it measures the cosine between the raw gradient and every weight's recent moves (an int8 copy) and nudges
  the pool's rate up while they agree and down while they disagree.
- bf16 weights get a transient Kahan remainder, so small steps are not lost to rounding.
- Its state is 1 byte per weight plus the factored second moments; `automagic_polarity_history` and
  `automagic_clip_threshold` do not apply to it.

</details>

<details><summary>Fused kernels and version notes</summary>

- On a CUDA GPU with Triton the step runs as ai-toolkit's fused kernels (since 4.161.0 Keel5's gains and final mask run
  in them too); elsewhere it runs the eager path (the same maths: the port was checked against ai-toolkit's file on
  CPU).
- Since 4.162.0 the tensors of one shape step together as one batch (a LoRA's down and up factors of each size): a few
  hundred GPU operations a step in all, where one tensor at a time took about 160 per tensor; tensors over a million
  elements keep their own step.
- Since 4.161.0 the eager path no longer waits on the GPU twice per matrix: upstream added each matrix's new direction
  with a GPU number as `alpha`, which PyTorch reads back to the host.
- Since 4.160.0 its stochastic rounding draws from a random stream of its own, seeded from the run's `seed`, so an
  Automagic 5 run leaves the trainer's own random draws (timesteps, noise) where a run with any other optimizer and the
  same seed has them: optimizer races compare like with like.

</details>

<details><summary>A fix from ai-toolkit, and one left out (4.170.0)</summary>

**A fix from ai-toolkit, and one left out** (4.170.0; its commit e933faf). A bf16 weight of exactly 0 with a leftover
rounding remainder no longer sticks at 0; the trainer's LoRAs and fine-tunes are fp32, so no run here met it.

- The same commit starts the direction tracked for each matrix at the whole first gradient, so that the very first
  update no longer moves element [0, 0] by about 3 times the average.
- That is not taken over: where a gradient is close to rank 1 (a LoRA on a modulation layer at batch size 1), it leaves
  only rounding noise to scale up.
- On such gradients the first step's cosine with the gradient fell from about 0.6 to 0 in a small test, and stayed there
  while the gradient kept its direction.
- The spike itself made no measurable difference.

</details>

**Momentum** (`automagic_momentum`, 0 = off, the default; since 4.170.0; `automagic5` only): ai-toolkit's newest step.
At its value, 0.9, a weight moves along an average of about the last 10 updates, not along the newest one, and the rate
is voted on against those 10 steps, not 64.

**Whether it is better is open**: in a small synthetic test built like LoRA training (batch 1, random noise levels, 2400
steps) the error was 5 to 16% lower on 8 of 8 seeds, in another with noisy gradients it was higher, and it has not been
tried on a real model.

Race `0` against `0.9` at full length with `race_drop_lowest: false`: where it won it was behind at step 600.

Keel ignores it (the log says so): its history gate needs the 64 steps, and its cautious mask holds for one step's
update, not for an average.

<details><summary>What it changes</summary>

- The second moments' beta2 goes from 0.999 to 0.99 with it. It takes no more memory.
- The average is not scaled back up, so where the gradient is noisy the steps get smaller (to about 0.23 of their size
  on pure noise) and the rate it settles on does not compare with one without momentum.

</details>

**Separate rates by depth** (`automagic_depth_rates`, since 4.168.0; off by default since 4.170.0, on before; Automagic
5, `keel5` and `keel5_fb`):

- **On**, Automagic 5 gives the matrices of a param group one learning rate per vote pool, and a LoRA has enough of them
  for two: the early and middle layers (0-88% of the depth) and the late ones (88-100%).
- **Off**, every layer shares one rate, voted on by all of them, as Automagic 3 does.

<details><summary>Why it is off, old configs, resuming and the Monitor</summary>

- ai-toolkit turned them off on 20 December 2026 because separate rates could sink; the two tied in small synthetic
  tests, and neither is measured on a real model.
- It can be raced.
- A saved config that names the setting keeps its value; one from before 4.168.0 does not name it and now trains with
  one rate (set it to `true` to go on as before).
- A resume with the switch flipped starts each new rate at the median of the saved ones.
- The Monitor shows the rates apart: the *Learning rate* tile names both, the *Learning rate* chart draws a line for
  each (also with `by_type` groups; up to 8 lines, one per group when there are more rates than that), and the log
  writes them every 100 steps (`learning rates: layers 0-88% 2.31e-04, layers 88-100% 1.12e-04`).
- The tile's main number stays their mean, weighted by size.

</details>

<details><summary>Automagic 4 is gone (4.159.0)</summary>

**Automagic 4 is gone** (4.159.0): ostris took it out of ai-toolkit's UI as not working right, and this port's fixed
controller did not rescue it in practice.

A config naming `automagic4` loads as `automagic5` (and `keel` / `keel_fb` as `keel5` / `keel5_fb`); its settings
`automagic_sensitivity_quantile`, `automagic_vote`, `automagic_max_lr_change` and `automagic_compile_slabs` are dropped
on load.

A training state saved by Automagic 4 or the first Keel resumes under Automagic 5 / Keel5: the weights, the second
moments and each pool's learning rate (the geometric median of its saved rates) carry over, the sign history and the
sensitivity reference go, and the log says so.

</details>

**The floor** (`automagic_min_lr`, also Keel's) is 2e-5 since 3.24.0; it was 1e-8.

When the rate sits on its floor for 100 steps the log says so once: check the samples, and raise the floor or switch to
`adamw` if learning has stalled.

<details><summary>Where the floor comes from, and a low start rate</summary>

- Trainers using ai-toolkit reported the adapted rate sinking to 1e-5 and below until learning stopped (its author
  confirmed it on MiniMax H3; users on Qwen-Image 2.1, FLUX.3 Klein, MOSS-Image, FIBO 2 and Ideogram 4), and fixed it
  with a floor of 2e-5 to 3e-5.
- The default floor at or above `learning_rate` drops to a fifth of it, so a low start rate can still go down.
- A floor you set yourself holds even then (the rate starts on it; since 4.164.0, before which it dropped to a fifth
  too).
- Set `automagic_min_lr: 1e-8` for the old behaviour (the Keel results in
  [docs/keel-test-results.md](docs/keel-test-results.md) were measured with it).

</details>

**Reset lr at Max lr** (`automagic_lr_reset`, off by default; `automagic_lr_reset_to: 0` = the start rate): opt-in for
Automagic 3, Automagic 5 and every Keel variant (silently ignored with other optimizers).

Each time a param group's adapted rate (with Automagic 5, a vote pool's) reaches `automagic_max_lr`, it drops back to
`automagic_lr_reset_to` (or `learning_rate` when 0) and training continues, forming a saw-tooth.

With `automagic_groups: by_type`, only the group that hit the ceiling resets. The reset value must be below
`automagic_max_lr`; if it is below the floor (`automagic_min_lr`), the run warns once and the reset lands on the floor.

Both keys can be raced; not measured yet.

**Late taper** (`automagic_taper`, 0 = off, the default; `automagic_taper_to: 0` = Min lr; since 4.169.0): for Automagic
3, Automagic 5 and every Keel variant (ignored with other optimizers, which have the LR schedules).

Over the last `automagic_taper` share of the steps (`0.25` = the last quarter) the learning rate falls along a cosine to
`automagic_taper_to`, so the weights settle.

**It takes learning away from the last steps, so give the run enough of them.**

Both keys can be raced, but with `race_drop_lowest: false`: a row dropped before the taper begins is judged without it.

<details><summary>How the taper runs, resuming, and a small test</summary>

- It matters mostly with a high floor: with `automagic_min_lr: 1e-4` the rate cannot settle under 1e-4 by itself.
- The curve starts at the rate the optimizer has when the taper begins, one curve per rate (a vote pool, a `by_type`
  group).
- The optimizer goes on adapting, but the taper caps it: it can go lower, not higher.
- The end rate must be below `automagic_max_lr` and may be below `automagic_min_lr`: the floor then comes down on the
  same curve, and only during the taper.
- The log says when it starts and where it ends, and the *Learning rate* chart shows it.
- A resume inside the taper goes on from the saved rate; a finished run resumed with more `steps` gets its floor back
  and adapts again until the new last share.
- A lookahead pull and the likeness controller still act on the rate, and it falls on from there.
- A run that stops early (likeness, held-out photos, the stop button) never reaches the end of it.
- Not tried on a real model; in a small synthetic test (1000 steps, 3 seeds, `0.25`) it ended level to about 1% better
  where learning had levelled off, and with an error about 1.5 to 1.7 times as large where the run was still improving
  fast.

</details>

**With LoRA Isolation** (and its pull-back on, `dop_weight` above 0) an Automagic or Keel pick trains with AdamW instead
(at the learning rate when it is between 1e-6 and 1e-3, else 2e-4; after Fizgig 9.7.6): Isolation's pull-back step every
`dop_every` steps flips each weight's update, and Automagic reads that as overshooting and lowers its rate to the floor
(Fizgig measured 1e-8 from the second epoch).

Start, the log and each race row say so. A state saved before this resumes its LoRA weights with a fresh AdamW.

Since 4.30.0 **Keep Automagic / Keel** (`isolation_keep_optimizer`, experimental, off by default) trains the pick as
picked under Isolation, within its own min and max lr. It is untested: Keel's behaviour under the pull-back has not been
measured, so watch the lr in the log.

<details><summary>Fine-tune windows, relays and resuming</summary>

- With either Automagic the next fine-tune window starts at the adapted rate instead of the configured one.
- A relay from a `by_type` winner into a single-group racer starts that racer at the median of the winner's rates.
- A training state saved by Automagic 3 resumes under Automagic 5 and the other way round (the rates and the second
  moments carry over, the sign history or the recent moves start fresh).
- A state of any other optimizer is refused with a message.
- Automagic hyper-parameters are not restored from a state, so the rails can change on resume (a lowered
  `automagic_max_lr` applies from the first step).
- `automagic_groups` must match, and a changed polarity history restarts Automagic 3's sign windows.

</details>

Whether either beats adamw8bit on the likeness probes is not measured, so the Wizard recommends adamw8bit for most
characters (Automagic 3 for one on Ideogram 4); race them (`race` rows with `optimizer`).

A reasonable start:

- `learning_rate: 1e-4` with `automagic_max_lr: 1e-3`.
- `automagic_groups: by_type` (with Keel use `single`, see below) on Krea 2, Qwen-Image 2.1, MOSS-Image and FIBO (their
  text-side layers are a small minority that one pooled vote drowns out; `txt_in` counts as text-side on Krea 2 and
  FIBO's timestep embedder as "other").
- For Automagic 3 a polarity history of 8 to 16.

The likeness controller's rate multiplier scales the adapted rate.

### Keel (`optimizer: keel5`): Automagic 5 for character LoRAs

Keel5 is Automagic 5 with seven additions aimed at identity (the design and the race plan that decides them are in
`docs/keel-optimizer.md`, written for the first Keel on Automagic 4, which 4.159.0 removed), and `keel5_fb` is the same
optimizer for the face and the body alike (below the list).

Every Automagic 5 setting applies; with every switch of its own off it is Automagic 5 to the bit (a test asserts it).

It has trained real LoRAs, but no race has compared its likeness with another optimizer's yet.

On Automagic 5 two of the additions do less:

- Automagic 5 divides each tensor's gradient by its own RMS, so the noise bands' scaling only matters between the
  micro-batches of one step.
- Its rotated step is not sign-preserving (since 4.160.0 the cautious mask runs again on that final step, below).

The measurements below were taken with the first Keel.

The seven additions, each explained in its box below:

| Addition | Setting (default) | What it does |
|---|---|---|
| Gauge preconditioner | `keel_gauge` (on) | keeps either LoRA factor from taking the whole update |
| Cautious mask | `keel_cautious` (on) | drops the parts of a step that point away from the gradient |
| Noise bands | `keel_bands` (8) | lets the quiet noise levels step as far as the loud ones |
| Consensus gate | `keel_consensus` (0.5) | moves a weight by how far the step's photos agree on it |
| History gate | `keel_history` (0, off) | asks the same over time instead of within a step |
| Lookahead | `keel_lookahead` (off) | pulls a run back toward its best-scoring weights |
| Face-token gain | `keel_face_gain` (off) | gives the weights that serve the face a larger step |

<details><summary>Gauge preconditioner (<code>keel_gauge</code>, on)</summary>

- **Gauge preconditioner** (`keel_gauge`, on): a LoRA's delta is `lora_up x lora_down`, and `(B S)(S^-1 A)` is the same
  delta for any invertible r x r `S`; Adam-style steps are not invariant to that split, so one factor tends to take most
  of the update while the other barely moves (LoRA-RITE, ICLR 2025).

  Riemannian preconditioned LoRA (Zhang & Pilanci, ICML 2024) restores the invariance with two r x r solves per layer
  before the gradient enters the moments: `lora_up`'s gradient is scaled by the inverse Gram of `lora_down` and the
  other way round.
  - The paper reports better quality and stability on a 6-image SD 1.5 fine-tune, and that equal rates for both factors
    then suffice (LoRA+ is not needed).
  - `keel_gauge_eps` (0.01) is the solve's floor as a fraction of the larger Gram's mean diagonal: `lora_up` starts at
    zero, so the still-small factor is scaled by about the identity until it has grown.
  - The solves run in `step()`, after gradient clipping; LoKr, OFT, DeLoRA, PSOFT and a fine-tune have no pairs, so
    there Keel is its Automagic (the log says so).
  - Since 4.11.0 the pairs are done in batches, not one at a time: pairs of the same shape are stacked (at most 256 MB
    at once), their r x r matrices inverted together and applied with one batched matrix multiply, the cautious mask on
    the stack. Same results to rounding (5e-7 to 3e-6 relative).
  - One pair at a time was thousands of small GPU launches per step: on an RTX 5090 with a rank-64 Krea 2 LoRA (1 MP,
    compiled) a step went from 1.285 to 1.200 s (-6.6%), and a slower CPU gains more.

</details>

<details><summary>Cautious mask (<code>keel_cautious</code>, on)</summary>

- **Cautious mask** (`keel_cautious`, on): Cautious Optimizers (ICLR 2026) zero an update element whose sign disagrees
  with the gradient's, so a step never climbs the loss along a weight.
  - Every scaling in Automagic 3's step is positive, so on its own its update has the gradient's sign and the mask would
    never fire; what can flip a sign is the gauge preconditioner, which mixes the r directions of a factor.
  - Keel therefore masks the preconditioned gradient against the raw one (the same as masking the update, since
    everything after it is positive; the masked elements also leave the second moment).
  - The kept share is logged every 250 steps; well under 100% means the preconditioner is fighting the gradient (raise
    `keel_gauge_eps`).
  - Automagic 5's rotation can flip a sign too, after that mask, so since 4.160.0 Keel5 masks Automagic 5's final update
    direction against the step's gradient as well (before its unit-RMS scaling, so the kept elements carry the step, and
    before its recent moves, so the lr controller sees the masked step): no element of a `keel5` step climbs its
    gradient, with the gauge on or off. That share is logged every 250 steps too.
  - Since 4.161.0 the mask and Keel's gains run inside Automagic 5's fused Triton kernels where they run (a CUDA GPU
    with Triton), and both kept shares are summed on the GPU and read back once per log line, not every step.

</details>

<details><summary>Noise bands (<code>keel_bands</code> 8, <code>keel_pair_sigma</code> on, <code>keel_band_weights</code>)</summary>

- **Noise bands** (`keel_bands` 8, `keel_pair_sigma` on, `keel_band_weights`): gradient power varies a lot with the
  noise level (Min-SNR; *Addressing Negative Transfer in Diffusion Models*; EDM2's learned per-level weights), and one
  second moment per weight is set by the loudest band, usually not the one where the face forms (sigma 0.2 to 0.5 at 1
  MP), so the quiet bands take small steps.
  - Each weight tensor keeps a running mean of the gradient power it sees per band (8 equal bands over logit sigma from
    -4 to 4, so sigma 0.02 to 0.98; the ends take what lies beyond).
  - Every micro-batch's gradient is scaled by sqrt(overall / band) as it lands (Keel's accumulation hook takes each one
    off `p.grad` into an fp32 sum), so it enters the second moment at the tensor's usual scale whatever its band and
    every band's step is sized alike.
  - A band is trusted after 8 steps that saw it, the lift is capped at 10x; a loop that hands the optimizer the step's
    sum, the parallel race, is normalised per step and only within one band.
  - `keel_pair_sigma` gives a step's micro-batches (and its DOP pass) one sigma: the consensus gate below needs it.
  - `keel_band_weights` then multiplies the step's update (not the decay) per band on purpose:
    - `""` flat.
    - `identity` a hump of 1.3 over sigma 0.12 to 0.5 falling to 0.5 at the ends.
    - `subject` a plateau of 1.2 to 1.3 over sigma 0.18 to 0.82 (where the face's detail and the body's silhouette form
      alike) falling to 0.6.
    - Or 8 numbers.
  - The measured imbalance (each band's gradient RMS relative to the overall, averaged over the tensors) is logged every
    250 steps.
  - `timestep_sampling` keeps deciding how often each band is visited; `loss_weighting` keeps changing which band's
    content the gradient carries within a step, but its scale effect is gone, which is the point.

</details>

<details><summary>Consensus gate (<code>keel_consensus</code> 0.5, <code>keel_consensus_power</code> 2)</summary>

- **Consensus gate** (`keel_consensus` 0.5, `keel_consensus_power` 2): the AND-mask (Parascandolo et al., ICLR 2021).
  - A character LoRA should learn what is true in every photo and not what varies between them, and moving a weight only
    where the per-example gradients agree in sign keeps the shared mechanism.
  - The hook adds the sign of every gradient of the step (micro-batches, the DOP pass) into an int8 buffer per tensor;
    with K gradients seen, the update is multiplied by `(1 - c) + c * (|agree| / K)^power` after the sensitivity balance
    and before the sign history, so the vote sees the gated magnitude.
  - `keel_consensus` 0 is off, 1 keeps only the unanimous elements.
  - It needs `gradient_accumulation` 2 or more (or the DOP pass); with one gradient per step it is 1, and so is it in
    the parallel race, which hands the optimizer the step's sum.
  - A data-parallel replica's gradient (the sum over its micro-batches) joins scaled by the step's band and as one vote.
  - `keel_consensus_mode` picks how the gradients vote:
    - `sign` (the above: one vote each, 1 byte per weight for the step).
    - `magnitude` (each weighted by its size: the update is gated by the size of the gradients' sum over the sum of
      their sizes, 4 bytes per weight for the step).
    - `auto` is sign for `keel5` / `keel3` and magnitude for `keel5_fb` / `keel3_fb`.
  - The difference shows in a step that mixes face crops and full shots: for a weight serving the body a crop's gradient
    is tiny with a random sign, a full vote against it under the sign rule and almost none under the magnitude rule.
  - The mean gate is logged every 250 steps; the copy check (`copy_check: on`) is where its effect on memorised
    backgrounds shows.

</details>

<details><summary>History gate (<code>keel_history</code>, off)</summary>

- **History gate** (`keel_history` 0 = off, `keel5` / `keel5_fb` only, since 4.168.0): the consensus gate's question
  asked of time instead of the step, so it works at `gradient_accumulation` 1, where the consensus gate has one vote and
  does nothing.
  - Automagic 5 keeps an average of each element's recent moves (about 64 steps); an element whose moves keep one
    direction over many photos has a large average, one that flips with every photo an average near 0.
  - The step of each element is scaled by `(1 - c) + c * a^2`, `c` the setting and `a` its average (this step included)
    over three times what random moves of this size would average, at most 1.
  - A steady element keeps its full step and pure noise about `1 - 0.89 c` of it (never less than `1 - c`).
  - It costs no memory.
  - The first 64 steps are untouched and the gate reaches full strength at step 128; a lookahead pull starts the warm-up
    again.
  - Only the step's size is scaled: the lr vote and the recent moves see the step without it.
  - The mean gate is logged every 250 steps, next to what pure noise would give.
  - **Off by default and never raced**: in two small synthetic tests on CPU (3 seeds each) runs with it learned a little
    slower at first and ended level or very slightly worse, because the self-tuned rate rose to make up for the smaller
    steps, and it did not reduce memorising.
  - Try 0.5 in a race before relying on it.

</details>

<details><summary>Lookahead (<code>keel_lookahead</code>, off)</summary>

- **Lookahead** (`keel_lookahead` off, `keel_lookahead_pullback` 0.5, `keel_lookahead_lr` 0.7, `keel_lookahead_lr_to` 0,
  `keel_lookahead_lock` off, `keel_lookahead_grace` 2). The likeness probes with the held-out judge are the one signal
  nothing trains on, and lookahead (Zhang et al. 2019) keeps slow weights and pulls the fast weights toward them; here
  the probe decides.
  - **How it works.** Keel keeps an fp32 anchor copy of every trained tensor in its state (parked, moved and relayed
    with the rest).
  - The first probe sets it, a probe that beats the anchor's smoothed score by the noise band moves it to the weights
    that scored (the weight average when `lora_ema` is on).
  - After more than `keel_lookahead_grace` probes without a gain the weights are pulled `keel_lookahead_pullback` of the
    way back toward the anchor (the average too) and every Automagic lr mirror is multiplied by `keel_lookahead_lr`.
  - The second moments and sign histories stay (on Automagic 5, since 4.160.0, its record of recent moves shrinks with
    the pull and its bf16 rounding remainder is dropped, since both describe the weights before it).
  - `keel_lookahead_lr_to` above 0 sets every lr mirror to that absolute rate at each pull instead of multiplying
    (clamped to `[automagic_min_lr, automagic_max_lr]`; must be below `automagic_max_lr`, and may be below
    `learning_rate`).
  - `keel_lookahead_lock` on: each pull also lowers every group's `max_lr` ceiling to the pulled rate for the rest of
    the run (persisted across a resume), preventing Keel from climbing back to the original ceiling (a full fine-tune's
    next layer window starts from the configured ceiling again).
  - No pull while the score rose since the previous probe, so a slow climb is never pulled and an oscillating run is
    damped to its best.
  - It costs one fp32 copy of the LoRA, and needs probes with face references.
  - With `probe_async` the anchor is the copy that was sent to the probe GPU, and the decision lands up to `probe_every`
    steps later, on the weights of that moment.

  Three opt-in extras (all off by default, bit for bit as before):

  - `keel_lookahead_holdout` makes the lookahead follow the held-out photos' subject score from the region sweeps (needs
    `holdout_images` or `holdout_percent` above 0; the sweeps read a fourth noise level, 0.9, so held-out scores are not
    comparable with runs on three levels).
  - `keel_lookahead_switch1` / `keel_lookahead_switch2` (with `keel_lookahead_switch1_lr` / `keel_lookahead_switch2_lr`)
    change the timestep sampling at the first and second pull, for example style, then logit_normal, then identity with
    a falling learning rate. The early stops wait for the last type; only a resume from a training state keeps the
    stage.
  - `keel_lookahead_stage1_min` / `_max` and `keel_lookahead_stage2_min` / `_max` (0 = no limit) bound the steps each
    timestep type runs: before its minimum nothing is pulled, and at its maximum the switch happens even while the score
    improves (with a pull back first), which is also the only way the timesteps switch when there are no probes or
    held-out sweeps to follow.
  - At each switch a LoRA is saved as `<job>_switch1_<type that finished>_<step>.safetensors` (`switch2` for the
    second): the weights after the pull, the weight average when that is on, so a new run started from it starts from
    the average. `keep_checkpoints` and trimming never delete these files.

</details>

<details><summary>Face-token gain (<code>keel_face_gain</code>, off)</summary>

- **Face-token gain** (`keel_face_gain` off, `keel_face_gain_max` 2, `keel_face_gain_beta` 0.9): weights whose gradient
  mostly flows through the face's tokens take a larger step, weights serving the background a smaller one.
  - A tap in every LoRA layer (armed per micro-batch with each sample's face box from its region map, so it needs face
    detection, `region_weights` or not) hands the optimizer, in the backward, the squared norm of `lora_up`'s gradient
    from the face tokens and from all tokens of the samples with a face: one extra rank-r product per layer and sample,
    no second backward.
  - Summed over the step's micro-batches, a pair's share of face energy against the median pair's, to the power
    `keel_face_gain` and within `[1 / max, max]`, is EMA'd (`beta`) into a per-pair gain that multiplies the update next
    to the consensus gate.
  - A positive scalar on the diffusion update, so the step still descends the diffusion loss and cannot be gamed toward
    features that fool a face recognizer (what the identity loss can do).
  - Pairs without a report keep their gain, so batches without a face change nothing; the gain's spread is logged every
    250 steps.
  - The LoRA layers' hook runs uncompiled (`compile_model` is turned off with it); the parallel race and a data-parallel
    replica's micro-batches are not tapped.
  - Under `keel5_fb` / `keel3_fb` the tap also measures the body's tokens (the person's cells outside the face box, so
    it needs the person masks) and a pair's gain combines its face share and its body share, each against its own median
    pair (the body covers many more tokens than the face), as a geometric mean weighted by `keel_body_weight` (1 =
    equal); a step of person-only photos moves the gain by the body alone, a step of face crops by the face alone.

</details>

**Keel (face + body)** (`optimizer: keel5_fb`) is the same optimizer for a LoRA that should hold the build as firmly as
the face: the consensus gate votes by magnitude and the face-token gain measures the body's tokens too (both above), and
`subject` band weights are its plateau over the face's and the body's noise levels.

Race it against `keel5`, then its parts one at a time (`keel_consensus_mode`, `keel_body_weight`, `keel_band_weights`);
not measured yet.

Use gradient accumulation of 2 or more, or the vote has nothing to compare.

<details><summary>What differs from <code>keel5</code>, and setting an equal focus</summary>

- With the magnitude vote switched off (`keel_consensus_mode: sign`) and the gain off it is `keel5` to the bit, and a
  `keel5` state resumes under it and back (one class).
- The gain is off by default in both, so with the defaults `keel5_fb` differs from `keel5` by the vote alone: set
  `keel_face_gain` (0.5 or 1) to bring the body share in, which also builds the person masks (SAM 3 or MediaPipe) for
  the region maps.
- The probes' combined score, which the lookahead and the best / stop decisions follow, is weighted `face_weight` 0.7 /
  `body_weight` 0.3 by default: set them equal for an equal focus (the log says so when the lookahead is on).

</details>

**Keel on Automagic 3** (`optimizer: keel3`, and `keel3_fb` for the face and the body) puts the same mechanisms on
Automagic 3's step and learning-rate controller instead of Automagic 5's.

- The gauge preconditioner, cautious mask, paired sigma, noise bands, consensus gate, lookahead and face gain are the
  same code with the same settings.
- What changes is the lr: it follows Automagic 3's extremes-only vote, with Automagic 3's polarity history and clip
  threshold.
- With every switch off it is `automagic3` to the bit.

Not raced yet: race it against `keel5` and `automagic3` before relying on it (`docs/keel-optimizer.md`, section 6.1).

All of it can be raced.

Against adamw8bit on one small Krea 2 set, the first Keel (on Automagic 4) repeated a face gain on two seeds but not a
body gain, so the Wizard keeps recommending adamw8bit for most characters, and never Keel.
[Results](docs/experimental-test-results.md) for this and the other experimental settings.

<details><summary>Which settings can be raced, and resuming under another optimizer</summary>

- `race` rows with `keel_gauge`, `keel_gauge_eps`, `keel_cautious`, `keel_pair_sigma`, `keel_bands`,
  `keel_band_weights`, `keel_consensus`, `keel_consensus_power`, `keel_consensus_mode`, `keel_history`, `keel_lookahead`
  and its five settings (pullback, lr, lr_to, lock, grace), `keel_face_gain` and its two, `keel_body_weight`.
- `optimizer` itself: `keel5` against `keel5_fb`, or against `keel3`.
- A Keel state resumes under its Automagic and the other way round (the band statistics start fresh when `keel_bands`
  changes; the anchor is dropped when the lookahead is off, the face gains when the face gain is).

</details>

What is measured so far is in `docs/keel-test-results.md`. On one small body-only set, over 8 seeds:

- One rate for every layer (`automagic_groups: single`) beat `by_type` by 4.4 body points (p = 0.03).
- `automagic_max_lr` at 1e-3, 5e-4 and 3e-4 tied at 1000 steps with every racer still improving.

Use `single`, keep or lower the ceiling as you prefer, and plan on more than 1000 steps. The other Keel settings have no
results yet.

<details><summary>For ai-toolkit users</summary>

**For ai-toolkit users** (MiniMax H3 and FLUX Klein were trained there before RulZ AI Trainer had its own ports):
`rulztrainer/optimizers/automagic5.py` is ai-toolkit's own Automagic 5 with Keel's two gain hooks added (unset, and with
`beta1=0.9, beta2=0.99, auto_pools=False`, its step is ai-toolkit's but for the direction's start), so there is nothing
to copy back.

- On H3, the `adaln_proj` layers call their raw weight, so a LoRA injected there receives no gradient (exclude them with
  `ignore_if_contains: ["adaln_proj"]`).
- Fizgig's ablations put identity in blocks 20 to 49.

</details>

## Identity training: what each step teaches (character LoRAs)

These levers change the training objective and data for likeness, all off by default:

- **Region-weighted loss** (`region_weights`): at cache time the largest face (InsightFace) and the person silhouette
  (SAM 3 with `body_backend: mediapipe+sam3`, else a MediaPipe landmark hull) are mapped onto the 16-px latent cells of
  each bucketed image and turned into a weight map (`face_loss_weight` 3 / `body_loss_weight` 1.5 /
  `background_loss_weight` 0.3, `face_margin`, `region_feather_cells`).
  - Each weight map is normalised to mean 1 and stored as `<stem>_regions.safetensors`.
  - The per-cell squared error is multiplied by it.
  - `region_prior_weight` adds an optional prior-preservation term on background cells toward the base model's
    prediction (extra forward).

<details><summary>Reduce the background sent through the model (<code>background_kept</code>)</summary>

- **Reduce the background sent through the model** (`background_kept: all | half | quarter`, after Fizgig's background
  thinning).
  - **Models:** Krea 2 since 4.64.0.
    - MOSS-Image, FIBO 2.0 (text-to-image LoRAs), Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B and 4B, Ideogram 4,
      Z-Image and Anima since 4.70.0.
    - MiniMax-H3-Image and P-H3-Image since 4.71.0.
    - Ideogram 4.6 since 4.78.0, not measured on a GPU.
  - **What a step sends:** with the region-weighted loss on, each step sends only some of a picture's image tokens
    through the model: every cell of the person mask and face box, a ring 2 cells wide around them, and a fresh random
    half or quarter of the rest of the background.
  - Each kept token keeps its own position.
  - The loss is the region-weighted loss over the kept cells, with their weights rescaled to mean 1 over them, so
    keeping every cell gives exactly the ordinary loss.
  - That rescaling also shifts weight toward the subject: on a thinned step the background holds less of the weight sum
    than with all (the log's "kept weight share" says how much of it the kept cells hold).
  - **Speed**, measured on a rented RTX PRO 6000 (1 MP, 300 steps, the same 62 pictures, the Wizard's model settings
    with one optimizer, learning rate and schedule for all):
    - Krea 2 (2026-12-06) half gave 25% and a quarter 35% faster steps than all (0.750, 0.562 and 0.490 s/step).
    - A quarter against all on 2026-12-07: MOSS-Image 36% faster, FLUX.2 Klein 9B and 4B 34%, Z-Image, FIBO 2.0 and
      Ideogram 4 33%, FLUX 3 Klein 32%, Qwen-Image 2.1 30%, MiniMax-H3-Image and P-H3-Image 21% (their 2x2-cell tokens
      and wider ring keep about 78% of the tokens, the others about 69%).
  - The peak memory stayed the same, because the full-size likeness probes set the peak.
  - **Likeness** showed no consistent change, from one run per setting: at step 300 the average over the 4 probe seeds
    was higher with a quarter on six models and lower on three, each difference under 1.5 standard errors of the seeds'
    spread (Ideogram 4 gained no likeness in either run).
  - Anima has not run on a GPU yet: its tests show on small models that a thinned step equals a full step with the
    dropped tokens hidden, not what it does to speed or likeness.
  - **Two-cell tokens.** On MiniMax-H3-Image and P-H3-Image one image token covers 2x2 cells (32 px): a token runs when
    any of its cells is the person or the face box, the ring is 2 tokens (64 px) wide, the share is counted in tokens,
    and the loss reads the 4 cells of each kept token.
  - Pictures without a person mask (a face box alone, regularisation pictures) train whole; the log counts them.
  - Samples, likeness probes, region sweeps and the memory calibration always use every token.
  - **Needs** `region_weights: true` and `batch_size: 1`, and is refused with the settings that read every token or the
    whole prediction: `isolation`, `id_loss_weight`, `attn_localize`, `id_align`, `body_align`, Keel's `keel_face_gain`,
    `hull_regions: parts`, the region watch and steering, `region_class_weights`, `element_boost`, `loss_type: band`,
    races and `multi_gpu: data_parallel` (`model_split` and block swap are fine).
  - On Windows the memory plan counts 1 GB more (a token count that changes every step holds spare memory).

</details>

- **Timestep emphasis**: `timestep_sampling: identity` (logit-normal mean -0.5, median sigma ~0.38),
  `content` (sigma = u^`content_power`, low-noise heavy) or `style` (mirror), plus `sigma_min` / `sigma_max`.
- **Automatic crops** (`crop_augment: face | face+bust`): a square face crop (`crop_face_scale` x face size) and a bust
  crop (`crop_bust_scale`) per image with a face.
  - The captions come from `crop_face_caption` / `crop_bust_caption` (`{caption}`, `{raw}`, `{trigger}`: the trigger
    word of the picture, its dataset's own if it has one).
  - They are skipped when the image is already a close-up or the crop would be tiny.
  - Crops are ordinary items (own latents, captions, region maps, loss-watch verdicts) and count as face-heavy for the
    curriculum; `crop_augment_weight` scales how often they are drawn.
- **LoRA+** (`lora_plus_ratio`, 16 = paper): the `lora_up` matrices train at lr x ratio for faster convergence
  (AdamW-style optimizers; ignored by Automagic 3 and 5, Keel and Hull). Resuming a state requires the same ratio.
- **Automagic lr groups** (`automagic_groups: by_type`, Automagic 3 and 5): text-side layers (Krea's text fusion and
  `txt_in`, MOSS's text projection, FIBO's perceiver, Qwen's `txt_in`), attention, feed-forward and the rest each adapt
  their own learning rate instead of one shared rate the largest group dominates.
  - Fizgig trains Krea 2 this way (its text fusion is the slow minority), with `automagic_polarity_history: 16`.
    Resuming a state requires the same setting.
- **Automagic 5** (`optimizer: automagic5`): ai-toolkit's newest self-tuning optimizer, a rotated Adafactor step with
  one learning rate for every layer (or by depth); experimental, not raced yet; see *Self-tuning optimizers* above.
- **Keel** (`optimizer: keel5`): Automagic 5 plus:
  - A preconditioner that keeps either LoRA factor from taking the whole update.
  - A mask against steps that point away from the gradient.
  - Noise bands so the quiet noise levels (where the face forms) step as far as the loud ones.
  - A consensus gate that moves a weight by how far the step's photos agree on it.
  - A history gate (off by default) that asks the same over time.
  - A probe-gated lookahead (off by default) that pulls a run back toward its best-scoring weights.
  - A face-token gain (off by default) that moves the weights serving the face more than the background's.
  - See *Keel* above and `docs/keel-optimizer.md`.
- **Keel (face + body)** (`optimizer: keel5_fb`): the same with the body's tokens in the gain and a consensus vote
  weighted by gradient size, for a LoRA that should hold the build as firmly as the face; see *Keel* above.
- **Keel on Automagic 3** (`optimizer: keel3`, `keel3_fb`): the same on Automagic 3's step and lr controller; not raced yet; see *Keel* above.

The face analysis cache is `<dataset>/.rulz_cache/faces.json`; the Train tab has preview buttons for region
maps and crops. It and the body analysis (`bodies.json`) are saved about once a minute while they run, so a run stopped
on the way goes on from there.

The **Identity training preset** (a switch in the Train tab's Job section, `--preset identity` on the CLI, or
`preset: identity` recorded in the YAML) applies the whole recommendation in one go and restores your previous settings
when switched off.

**Suggested recipe:** `region_weights: true`, `lora_plus_ratio: 4` with `adamw8bit`, crops only from high-resolution
photos (`crop_augment_min_px: 0` means crops are never upscaled), timesteps at `logit_normal`; treat `identity`
timesteps and the curriculum as options to A/B with the probes.

<details><summary>What was measured on a small synthetic set</summary>

A 5-image synthetic character set (120 steps, probes every 20 steps, same seeds, face likeness EMA at step 100; baseline
74.2):

- region-weighted loss 76.0.
- LoRA+ ratio 4 74.7.
- `identity` timesteps 73.9.
- Auto crops 65.5 (the only crops available were 300 px and had to be upscaled).
- Everything combined with LoRA+ 16: 63.1 (unstable, loss 40% higher).

</details>

In the Wizard, *Character / person* then asks how much of the person the likeness covers, and sets the loss weights
(face region / person region), the score weights, the crops and the probes for it:

| Focus | Loss face / person | Score face / body | Crops | Probes |
|---|---|---|---|---|
| Face only | 3 / 1 | 100% / 0 | face | face only (no body references) |
| Face focus (the recipe) | 3 / 1.5 | 70% / 30% | face + bust | both |
| Face and body | 1.5 / 1.5 | 50% / 50% | face + bust | both |
| Body focus | 1.5 / 3 | 30% / 70% | face + bust | both |
| Body only | 1 / 3 | 0 / 100% | none | body only (no face references) |

The curriculum is on for the three in the middle. The wizard also recommends the adapter (OFT for a person on Krea 2,
LoKr factor 4 for one on Ideogram 4, a LoRA otherwise), block swap for a card the model does not fit, LoRA Isolation,
the look warm-up and how many checkpoints to keep.

### Experimental: direct identity loss

`id_loss_weight > 0` (default 0 = off; the applied weight is capped at 0.5) adds a face-recognition term to the
diffusion loss.

On every `id_loss_every`-th training sample with `sigma <= id_loss_sigma_max` (0.35) and a cached face at least
`id_loss_min_face_cells` (4) latent cells wide, the trainer decodes the face from the predicted clean picture and
compares it with your references.

<details><summary>How the term is computed</summary>

- It forms the predicted clean latent `x0 = noisy - sigma * pred`.
- It crops the face cells plus `id_loss_margin_cells` (2) of context, decodes only that crop with gradients
  (`decode_latents_grad`).
- It aligns it to the 5-point face template with a differentiable affine warp built from the cached landmarks.
- It embeds it and adds `weight * (1 - cos(embedding, reference))`.
- The reference is one random face reference per step (`id_loss_random_ref`) or their mean embedding.

</details>

- Backends (`id_loss_backend`): `arcface` ports InsightFace's `buffalo_l/w600k_r50.onnx` to torch with `onnx2torch`
  (installed by `requirements.txt`; a self-check against the ONNX scorer on a reference face must reach cosine > 0.99,
  else the loss is disabled).
  - With `face_model: buffalo_l` (the default) this is the very network the face probe scores with, so **the probe
    metric becomes the training target** and can climb without a real likeness gain.
  - With `face_model: antelopev2` the probe scores with ArcFace R100, a related but different network, while the loss
    still trains on `buffalo_l`'s R50.
  - `facenet` uses a vendored InceptionResnetV1 with VGGFace2 weights (downloaded once to `models/facenet/`) and keeps
    the probe an independent check.
- Needs `face_refs` (the reference identity) and builds the face cells / landmarks cache even without `region_weights`
  (person masks are skipped then).
  - Runs on the primary GPU only (data parallel: the other replicas train on the diffusion loss alone).
- Guard: with probes on, if the smoothed face score falls more than 2 x `likeness_noise_band` below its best for
  two probes in a row, the controller vetoes the identity loss for the rest of the run (logged, `id_loss_vetoed`
  in the status).
- The Monitor loss chart shows the identity loss (smoothed, right axis); the step log reports its mean, sample
  count, seconds per sample and the peak VRAM.

<details><summary>Cost and effect, measured on a small synthetic set</summary>

Measured on an 8-image synthetic character set (512 px, base int8, rank 16, lr 2e-4, 80 steps, one 16 GB card, arcface,
weight 0.2; 22 of 80 steps had an eligible sample):

- The ArcFace port matched ONNX at cosine 0.9998.
- The decoder runs as a bf16 copy with gradient checkpointing (an 18 x 18-cell face crop costs ~0.6 GB for forward +
  backward instead of 3.5 GB in fp32).
- Peak VRAM 8.0 GB vs 6.05 GB without the loss (+2 GB including the extra VAE and face network).
- Time per step: 0.86 vs 0.80 s/it (+7%).
- The identity loss fell from 0.86 (steps 10-25) to 0.61 (27-43) to 0.47 (51-79).
- A control with the same draws and a negligible weight (1e-6, measured only) fell 0.88 / 0.68 / 0.54, so most of the
  drop is ordinary learning and the loss adds roughly 0.07 on top in this short run.

</details>

Treat it as an experiment to A/B against the probes (with the facenet backend for an independent score), not a default.

### Trigger attention and identity alignment (`attn_localize`, `id_align`)

Three training-only losses that read the model's insides and reuse what the trainer already has (the region maps' person
mask and face box, the face analysis); the saved LoRA is the same kind of file.

All three are switches in the Region-weighted loss section (*Trigger attention and identity alignment*) and among the
Wizard's experimental extras, and race keys.

None of them is measured for likeness yet: race them against the run's own settings.

<details><summary>How the three losses work, and what was checked</summary>

- **Attention localization** (`attn_localize`, weight `attn_localize_weight` 0.05). In a few attention layers
  (`attn_localize_layers`; auto: a third and half of the depth, FIBO 2.0's injection blocks) every image token's
  attention over the caption is read (softmax over the text tokens, averaged over heads) and the share that goes to the
  trigger word's tokens forms a map over the picture. Normalized to sum 1, the loss is the part of that map off the
  subject: 1 - share on the person mask and face box.
  - It binds the identity to the trigger and keeps it off the background and other people, the kind of positional
    supervision MultiCrafter (2025) put on FLUX's attention to stop attributes leaking between subjects.
  - The trigger's tokens are found in each cached caption with the model's own tokenizer and prompt template (each
    dataset's trigger, Isolation's fused words, caption dropout's prompt).
  - FIBO 2.0 condenses the caption into Perceiver gist tokens, so it is read in the cross-attention of its injection
    blocks.
  - Person masks are built for it even without the region-weighted loss. Needs a trigger word.
  - In LoRA Isolation's side-by-side pairs (the subject next to a generated stranger) the subject's panel is the region,
    so the trigger's attention on the stranger counts against it: MultiCrafter's case of two subjects in one picture.
    The step log counts the pairs it saw.
- **Identity alignment** (`id_align`, weight `id_align_weight` 0.05, block `id_align_layer`; auto: a third of the
  depth). After that block, the image tokens inside the face box are averaged and a small MLP (about 7M weights on Krea
  2, its own AdamW, never saved) maps them onto that photo's ArcFace embedding (stored with the face analysis); the loss
  is 1 - cosine.
  - It is REPA's representation alignment (Yu et al. 2024) pointed at identity: feedback at every noise level, where the
    identity loss above needs a nearly clean prediction and a VAE decode.
- **Body alignment** (`body_align`, weight `body_align_weight` 0.05, the same block). The same for the build: the image
  tokens of the person outside the face box (the region maps' person mask) are averaged and a second small MLP maps them
  onto that photo's DINOv2 body-window embedding, the one the body probe scores with (the neck to mid-thigh, upright,
  cut out on grey; cached in `bodies.json`).
  - Photos that do not show the window, or have no person mask, are left out; person masks are built for it even without
    the region-weighted loss.
- How it runs: the trainer arms taps on the model for a batch, the main forward records, nothing records on later
  forwards, and a checkpointed block that recomputes in the backward computes the same tensors again (the gradients
  match an unchecked run exactly on all three models).
  - Tapped blocks run uncompiled.
  - Data parallel: localization on every GPU, alignment on the first (like the identity loss).
  - Not in the parallel race or a fine-tune.
- Checked on real models at 0.25 MP (16 GB card), both losses in one short run:
  - Krea 2 (blocks 9 and 14; steps as long as without them; the trigger's attention off the subject 0.87 -> 0.84 over 10
    steps).
  - MOSS-Image (blocks 14 and 21).
  - FIBO 2.0 (its five injection blocks).
  - A Krea 2 race with a row for each trained, probed and dropped them like any other configuration.
  - The trigger's tokens were found in every cached caption on all three.

</details>

## Likeness probes and controller (character LoRAs)

With face or body references set, `probe_every: N` renders a fixed-seed test picture every N steps and scores how
close it is to the person.

- **Face:** a headshot from `probe_face_prompt`, square, at `probe_size`.
- **Body:** a full-body image from `probe_body_prompt`, a 2:3 portrait with the same pixel count.
- Both render as the samples do ([Preview recipe](#preview-recipe-fizgig-or-classic-preview_recipe)), usually in a few steps. The scores go to `likeness.jsonl` and a Monitor chart.

The controller can act on the scores: keep the best checkpoint, stop early, steer the learning rate and balance face
against body. Each part has its own switch.

<details><summary>How a probe is rendered, smoothed and logged</summary>

- Each probe renders `probe_seeds` seeds and averages the scores. The step-0 probe, the zero of the normalized scale,
  renders at least `probe_floor_seeds` (4).
- Scores are smoothed with `probe_ema`, and only changes beyond `likeness_noise_band` count.
- The last step is always probed too, whether or not `probe_every` divides `steps`, so the final LoRA has its own
  score (it can be the best).
- Every probe record also keeps each seed's own score: `face_seeds`, `body_seeds`, their normalized
  `face_norm_seeds` / `body_norm_seeds`, and `combined_seeds`. A seed is None where a render had no face or body, or,
  since 3.19.0, a face left unscored by the second-face or small-face check.
- So `python -m rulztrainer.likeness_stats <job folder>` reports a finished run's probe noise: the seed-to-seed spread
  inside a probe and the per-seed change between consecutive probes (see
  [Probe noise check](#probe-noise-check-noise_files)).

</details>

<details><summary>What the controller does with the scores</summary>

- keeps `<job>_best.safetensors` at the best smoothed combined score (`likeness_track_best`) and stops after
  `likeness_patience` probes without improvement;
- on their own switches (off by default), also keeps `<job>_best_face.safetensors` at the best smoothed face score
  (`likeness_track_best_face`) and `<job>_best_body.safetensors` at the best smoothed body score
  (`likeness_track_best_body`), whatever the other part and the combined score do then; the same noise-band rule
  decides a new best. In a race each configuration keeps its own (`<job>_<name>_best_face.safetensors`);
- by default replaces a best checkpoint only when the smoothed score beats it by more than the noise band, so a probe
  can log a smoothed score a little above `best` (35.1 against best 34.1 with the 1.0 band) without a new save. With
  *New best on any rise* (`likeness_best_any_rise`) any higher smoothed score replaces the overall, face and body best
  files. Either way early stop and the resolution step-up count only a rise beyond the band as progress;
- hill-climbs a bounded learning-rate multiplier (`likeness_lr_control`, `likeness_lr_min/max/step`): up while the
  smoothed score rises, down when it falls. It works with AdamW-style optimizers (through the scheduler) and with
  Automagic 3 and 5 (by scaling their adaptive lr tensors), which keep doing their own per-step adaptation;
- applies a face/body curriculum (`likeness_curriculum`): when the face score lags the body score, close-up dataset
  images (largest face >= 3% of the image, classified once with the face detector) are sampled more often and the
  timestep distribution shifts toward lower noise where facial detail forms; the reverse when the body lags. Strength
  0..1.

</details>

<details><summary>When the body probe turns into portraits</summary>

**The body probe's framing.** A body probe render in which the body scorer finds no body to measure (a
head-and-shoulders picture where a body was asked for) used to show only as a missing score. The log now says how many
renders of a probe that is (`Body probe framing step N: 5 of 8 renders show no measurable body`), and `likeness.jsonl`
keeps it (`body_probes`, `body_missing`).

- `likeness_curriculum_framing` (0 = off, experimental and never run in a real training; it acts only with
  `likeness_framing: false`, below) lets the curriculum read it: a render without a body counts against the body, so a
  body probe that has turned into portraits pulls the sampling towards the full-body photos instead of leaving the
  curriculum on a stale body score. At 1 a probe with no body in any render reads as a body score of 0.
- It was added after five Qwen-Image 2.1 runs lost the body probe's framing in this way with nothing reacting to it.
- On a Qwen-Image 2.1 fine-tune the count read 2 of 8 at step 600, 4 at step 1000 and 8 of 8 from step 1600, a
  thousand steps before the body score itself went missing.
- With most renders gone, the few that are left can lift the combined score (62.5 from 2 renders), so look at the
  count before trusting a late best. The [prompt check](#probe-prompt-presets-and-the-prompt-check) counts the same
  drift against the step-0 probe, for any probe prompt, and `likeness_best_min_kept` holds such a best back.

</details>

<details><summary>How lost body renders count (likeness_framing)</summary>

**Lost renders count against the body score (`likeness_framing`, on by default since 3.4.0).** A body probe render
with no measurable body counts as zero in the body score, against the share that showed one at the first probe, and
one render's score stops at the top of the scale. Before, the body score was the mean of the renders that still showed
a body and stayed where it was when none did.

- In nine runs on a Qwen-Image 2.1 fine-tune that put the best checkpoint on a probe that had lost at least half its
  body renders in eight: a body score of 94 from three renders, 114 from one, and new bests at probes with no body at
  all.
- Fed through the new rule, the same probes move those bests from steps 1400 to 2000 back to steps 400 to 1200, where
  the held-out photos and FaceNet peak, and leave the one run that kept its framing where it was ([the
  table](docs/experimental-test-results.md)). The log's framing line gives the measured score beside the counted one,
  and `likeness.jsonl` keeps it (`body_measured`).
- Everything that reads the body score follows: the best checkpoints, early stop, the lr control, a race's scores and
  the curriculum (so `likeness_curriculum_framing` has nothing left to add while this is on); since 3.18.0 also the
  per-seed scores that `race_drop_confidence` and the noise numbers read, which before counted a seed without a body
  as its face score alone.
- `likeness_framing: false` brings the old score back. The rule was replayed on recorded probes; it has not yet
  decided a training.

</details>

The scores never enter the loss; they steer data, lr and stopping. Use the same reference set and prompts for a whole
run so the series is comparable.

<details><summary>Faces that fill the frame</summary>

The face detector rescales every image to `face_det_size` and misses a face that fills the frame (a tight headshot
probe: its box spanned 87% of the image), so when it finds nothing the image is retried shrunk to a half and a quarter
at the centre of a canvas of its own size, where the same face is found with confidence 0.9; the embedding is then
taken from the full-resolution face.

</details>

**Body score.** `body_score` picks how the body is judged. `appearance` is the default.

| `body_score` | What it compares |
| --- | --- |
| `appearance` | the look of the body, neck to mid-thigh, against the reference photos |
| `anchored` | the same body window, measured from the base model toward the references; tested on one character so far |
| `proportions` | the older match of 2D skeleton ratios |
| `skeleton3d` | bone-length ratios from MediaPipe's 3D landmarks |
| `smplx`, `smplx_ratio` | body measurements from NLF's SMPL-X fit. The NLF weights are for noncommercial research use and are not downloaded for you |

<details><summary>appearance and proportions in detail</summary>

**Body score** (`body_score`). `appearance` (the default): a DINOv2-base embedding of the *body window*, scored like
the face as the best cosine match against the references, in percent.

- The window is the body from the neck to mid-thigh: MediaPipe's shoulders and hips set its position and scale (1.6
  torso lengths wide, from 0.15 above the shoulder line to 1.75 below it), the image is turned so the shoulder-to-hip
  line points straight down, and everything outside MediaPipe's person mask turns grey.
- The same part of the body then sits the same way up and at the same scale in every photo and probe, so lying,
  leaning and distant bodies compare with standing close ones, and the background, the head (the face score's job) and
  the framing drop out.
- Only the reference photos whose window lies at least 90% inside the frame are compared (close-ups have no hips,
  waist-up shots no thighs); with fewer than two such photos every photo with shoulders and hips counts, with a
  warning. The window is letterboxed to a square, not centre-cropped.
- Measured on a real run (60 photos: 20 close-ups, 40 medium to full-body shots; Krea 2, probes every 60 steps to step
  960): the earlier input, the padded pose box through DINOv2's 224 px centre crop, kept half of a standing body and
  was matched against the close-ups too, so the base model's stranger outscored the person's own photos against each
  other (0.73 against 0.67) and the score had no relation to training (rank correlation -0.13 with the step).
- The window against the 16 photos that show it rose with training (+0.94; most of the rise survives in greyscale, so
  body shape and skin rather than lighting), from 0 to about half of the way to the references by step 960 while the
  face reached them.
- Krea 2 draws a 2:3 "full body" probe from head to thigh, which the window covers. Build, skin and hair count, and
  clothing too, so vary the outfits among the references. The model (350 MB, `facebook/dinov2-base`) downloads on
  first use and runs on `body_device`.
- `proportions`: the older match of skeleton ratios (shoulder/hip width, leg/height, ...) against the references'
  median, plus SAM 3 silhouette widths with `body_backend: mediapipe+sam3`; proportions in a photo shift with pose and
  camera angle, so this score can fall while the image gets closer.

</details>

<details><summary>anchored in detail</summary>

`anchored` (`bodyanchor.py`) measures the body from the base model toward the references instead of against the
references alone:

- *window*: the `appearance` body window (neck to mid-thigh, upright, cut out on grey);
- *canonical form*: each colour channel of the person's pixels standardised (mean 0.5, sd 0.18), then the window
  shrunk to 72 px tall and back up, so colour grade, exposure, grain and sharpness drop out while build, shading,
  skin, hair and the clothing's shape stay;
- *embeddings*: SigLIP 2 (`google/siglip2-base-patch16-384`, its image half) and DINOv2-base's CLS token, each on the
  canonical window letterboxed to a square;
- *strangers*: the step-0 probe's body renders, the base model without the LoRA on the body probe prompt. That probe
  renders 8 seeds for this score (it runs even with `probe_at_start` off), and its embeddings are kept in
  `probes/body_strangers.npz` for a resumed run;
- *score*: per model, 100 x (x - strangers' mean) . d / |d|^2 with d = references' mean - strangers' mean, the two
  models averaged. 0 = the strangers' mean, 100 = the references' mean, linear, so it can dip below 0 or pass
  100. On the likeness scale it stays as it is (no span, no curve: `body_scale_span` / `_curve` don't apply).

**Why.** On a comparison of five Qwen-Image 2.1 LoRA runs of one woman (10 body photos, a body probe of one bikini
scene, a sample every 200 steps to 2,000, and 25 base-model renders of that probe as strangers), every absolute body
score rated her own photos against each other at or below the base model's strangers.

The photos differ far more in pose, outfit, light and framing than the base model's woman differs from her, so the
references' own level sat under the floor. Each score was graded on the late samples (steps 1,000 to 2,000) against
the strangers:

| Body score | Late samples above a stranger | Her own photo in the probe scene | Restyled strangers' rise |
|---|---|---|---|
| `anchored` | **96%** | **+7.0 spreads** | 0.1 spreads |
| `anchored` on SigLIP 2 alone | 89% | +4.2 | 0.0 |
| raw window, fitted direction (rejected) | 98% | +12.2 | **5.5** |
| `appearance` (best match) | 80% | -3.9 | n/a |
| `smplx` (knee check eased), `skeleton3d`, `proportions` | 34-59% | n/a | n/a |

A spread is the strangers' own standard deviation. "Restyled strangers" are strangers recoloured, softened and grained
like the references: the photos were darker, more saturated and softer than the renders, and a score fitted on the raw
window learned that look (it ranked the softest run first); the canonical form takes it out.

- With 4 strangers the ranking of the 50 samples agreed with the 25-stranger one at 0.97, with 8 at 0.98. A typical
  reference scores ~80 against the others, and her own photo in the probe scene 40: a probe in one fixed outfit and
  scene stays well below 100, so compare runs and checkpoints with each other.
- A LoRA also pulls the pose toward the dataset's, and the window keeps the pose. It is tested on one character so
  far, so `appearance` stays the default. The two models (about 1.9 GB of downloads, SigLIP 2's file holding its
  unused text half too; about 0.4 GB on the GPU) run on `body_device`.

</details>

<details><summary>skeleton3d, smplx and smplx_ratio in detail</summary>

`skeleton3d`, `smplx` and `smplx_ratio` measure proportions so that a bent leg is still the same leg (`bodyshape.py`):

- `skeleton3d`: bone-length ratios from MediaPipe's 3D landmarks (its own depth estimate): shoulder / hip width, torso
  / leg, thigh / shin, upper arm / forearm, arm / torso, shoulder width / torso, head / shoulder width. The person
  mask's widths at the shoulder, waist, hip and thigh (and waist / hip) count only where the person stands upright,
  legs straight, facing the camera, head to feet in the frame: the one view where a width is a width.
- `smplx`: NLF (Neural Localizer Fields, Sarandi & Pons-Moll, NeurIPS 2024) fits the SMPL-X body model to the person;
  its 10 shape parameters rebuild the body in the model's T-pose (the model ships inside NLF's file), where it is
  measured: shoulder width, leg, torso and arm length, and the bust, waist, hip and thigh girths (the perimeter of the
  mesh's slice, as a tape measure takes it), all over the height, plus waist / hip.
  - A picture needs the shoulders, hips and knees in the frame. NLF's shape prior is eased (`beta_regularizer` 1,
    NLF's default 10 pulls every body toward the average).
  - NLF's weights are for noncommercial research use and are not downloaded for you: put
    `nlf_l_multi_0.3.2.patch6.torchscript` (550 MB, [isarandi/nlf
    v0.3.2](https://github.com/isarandi/nlf/releases/tag/v0.3.2)) in `models/nlf/` or set `nlf_model`. About 0.35 s a
    picture on an RTX 4060 Ti; it waits on the CPU between probes and runs on `body_device`.
- `smplx_ratio`: the same NLF fit, measured the way the ai-toolkit fork's identity eval does: nine measurements over
  the neck-to-knee height (shoulder width; torso, thigh, upper arm and forearm length; chest, waist, hip and thigh
  girth), compared with the references' median by log ratio (below). Same model, same requirements, same time.

`skeleton3d` and `smplx` compare through a calibrated profile: per measurement the references' median and their own
spread (a robust standard deviation, at least 3% of the median), so a measurement that varies a lot between the photos
of the one person counts for little; the score is the mean of exp(-z^2 / 2) over the shared measurements, and the
references' own level is each reference against the others.

Clothing, skin and nudity do not count, unlike `appearance`.

Measured on one woman's 19 photos (14 close-ups or selfies) and the 1,160 body probes of 32 MOSS-Image runs:

| Body score | Photos measured | References' own level | Stranger (step 0) | Rise with training | Noise (one seed) |
|---|---|---|---|---|---|
| `proportions` (2D) | 18 | 64.0 | **82.2** | +3.1 | 3.0 |
| `skeleton3d` | 18 | 55.5 | 58.7 | +6.1 | 3.8 |
| `smplx` | 5 (down to the knees) | 68.5 | **31.6** | **+15.8** | 5.1 |

The 2D ratios score a stranger above the person's own photos; the 3D bone ratios are steadier across her photos (3-9%
against 15-50% in 2D) but adults' bone proportions differ less than that, so a stranger still lands at her level.

SMPL-X separates them: her photos measure a fuller build than the base model's default woman (waist / height 0.52
against 0.38, bust 0.64 against 0.53, waist / hip 0.82 against 0.68), training moved the probes toward it (the best
run to 0.48, 0.61 and 0.76), and limb lengths matched everywhere (they carry no identity here). Five photos are a thin
profile, most of them sitting or kneeling: a few standing full-length photos make it sturdier.

`smplx_ratio` drops the spread: the score is exp(-3 x the mean |log(measurement / the references' median)|), as a
percent (5% off on every measurement reads ~86), and the references' own level is again each against the others. On
the same photos and the 998 body probes of 26 of those runs, with the rise and the gap counted in seed-noise units
(how far one probe's seeds spread):

| Body score | Photos measured | References' own level | Stranger (step 0) | Noise (one seed) | Her photos over the stranger | Rise with training (last 3 probes) |
|---|---|---|---|---|---|---|
| `smplx` | 5 | 68.4 | 31.7 | 4.5 | 10.8 x noise | 3.2 x noise |
| `smplx_ratio` | 5 | 89.9 | 72.5 | 2.3 | 8.4 x noise | **4.9 x noise** |

Both tell her photos from the base model's woman by a wide margin; `smplx_ratio` shows training progress about 1.5x as
clearly, so its best checkpoint, early stop and race decisions rest on steadier differences. On the normalized scale
her photos read ~64 on both; the late probes ~34 with `smplx_ratio` against ~16 with `smplx`.

The same test ran the fork's own body models (SAM 3D Body and SMPLest-X) on these pictures: SAM 3D Body could not tell
her photos from the base model's (3 of 19 photos measured), and SMPLest-X separated them less clearly than NLF did.

</details>

Face and body scores are put on one scale before anything uses them: 0 = a stranger, 100 = the references' own level.

<details><summary>How raw scores are put on the scale (likeness_normalize)</summary>

**One scale for face and body** (`likeness_normalize`, on by default). Raw, the two scores are not comparable: the
face score is an ArcFace cosine (a stranger scores ~10-25, your references against each other ~60-80), the proportion
body score a match where every human already scores ~80 and the references ~90-96.

- A run's face score moves ~60 points, a proportion body score ~10, so a 0.7 / 0.3 average is really ~93% face and
  "the face lags the body" is true all run.
- Each score is therefore mapped first onto one scale, 0 = what a stranger scores and 100 = what a typical reference
  scores against the others: the floor is the step-0 probe (the base model without the LoRA; `probe_at_start`,
  rendered with at least `probe_floor_seeds` seeds, default 4, for a steadier zero) or a default (face 20, body 80),
  the ceiling the median of each reference's best match among the others when two or more are given (the statistic a
  probe is scored with; faces cut off by the frame left out), or a default (face 75, body 90).
- The `anchored` body score is on this scale by construction (0 = the step-0 probe's renders, 100 = the references'
  mean) and is used as it is. The ceiling is raised to at least 10 face / 8 body points above the floor when the
  step-0 score is at or above it, and scores stop at 100: matching the references better than a typical one of them is
  no more likeness (a probe that copies one photo reads higher).
- The median replaced the mean because hard references (profile views, cut-off faces) pull the mean below what a clean
  front-facing probe scores: on a real run a typical probe read 108% against the mean and 100% against the median.

</details>

<details><summary>Why the scale is stretched and curved (face_scale_span, body_scale_span)</summary>

**The face scale is stretched and curved** (`face_scale_span` 1.35, `face_scale_curve` 1.5; 1 and 1 give the plain
scale above). An ArcFace cosine saturates: a decent likeness already matches the references' best-match level, so the
face read ~90 and then sat at 100 while the pictures still improved, and read far above the body (on a real run face
90 against body 51 for pictures judged equally close).

The face's 100 now sits `face_scale_span` times as far above the stranger as the references do, and the face score is
its position on that scale raised to `face_scale_curve`. A face that read 90 now reads ~54, your references' own face
level reads ~64, and the score keeps growing beyond it.

**The body scale is stretched and curved the same way** (`body_scale_span` 1.35, `body_scale_curve` 1.5, since
v2.2.0).

- With the face alone stretched the body read 100 while the face read 50-60: a DINOv2 body score saturates too,
  because a probe that copies the photos' outfit and setting matches them better than the references, in their varied
  outfits and poses, match each other, and where the references' own body match sits close to the base model's (a
  ceiling only `MIN_SPAN` above the floor) a few points of gain read 100.
- The body's ceiling now also sits at least halfway from the floor to a perfect match (a real run's 73.3 -> 81.3
  becomes 73.3 -> 86.7 before the stretch). Now the references' own level reads ~64 on both scales, a reference-level
  body no longer outscores a reference-level face, and 100 is out of reach of a probe that only copies the photos (raw
  100 reads ~84 with an ordinary scale).
- Set both body numbers to 1 for the old body scale. The scale in force is kept in each probe record's `scale`, with
  the curves; runs saved before these changes used the plain scales, so compare their face (before v2.0) and body
  (before v2.2.0) numbers with care. The ComfyUI nodes use the same scale.

</details>

<details><summary>What uses the normalized scores, and scores past the references</summary>

The combined score, the noise band, the curriculum gap, the lr control, the best checkpoint, early stop and the race
drops all use the normalized values. The Monitor and the Samples tab show only the normalized scores (the log and
`likeness.jsonl` keep the raw face / body next to them as `face`, `body`, `face_norm`, `body_norm`, `scale`); probe
images carry their overall / face / body score underneath.

In a race, the Monitor and the Samples tab put the same generation (step, prompt or probe kind, seed) of every
configuration side by side (on the Monitor, under a heading per prompt or probe image). Earlier runs' `likeness.jsonl`
keep their raw combined scores.

**Past the references** (logged only). The normalized score stops at 100, so it cannot show a probe that matches the
references better than they match each other, a sign it is copying them rather than learning the person.

- Each `likeness.jsonl` record keeps `face_over` / `body_over` (and `gold_over` with the gold face): the raw score's
  place from the step-0 floor (0) to the references' own level (1), unclipped and before the span's stretch (the
  body's over the renders that show one, before `likeness_framing` counts the lost ones).
- A probe above 1 logs a "past the references' own level" line; it decides nothing (see also the [copy
  check](#copy-check-copy_check)). Since 3.19.0 each record also names what its scores measured (`face_model`,
  `body_score`), so a reader of the run's scale, such as the ComfyUI likeness nodes, applies it only to scores of the
  same kind.

</details>

<details><summary>Export the scores as a spreadsheet</summary>

**Export spreadsheet** (Monitor, *Likeness probes & controller*, during or after a run) downloads
`<job>_likeness.xlsx`, also written into the job folder: *Updated scores* has every probe's smoothed and per-probe
face, body and combined score and the best smoothed combined score with its step; *Raw probe scores* the raw
similarities; *Scale* the run's floors (the step-0 probe), its references' own levels, the span and curve of each
scale, the weights and the smoothing.

- The scores are Excel formulas of the raw scores and the Scale sheet, so editing a span, a curve or a weight rescores
  the run (a run from before a scale change is shown on the span and curve its config has now).
- In a race each configuration, and the winner after the race, gets its own pair of sheets and its own Scale column.
  Without the WebUI: `python -c "from rulztrainer import likeness_export; likeness_export.export('output/<job>')"`.
  The Scale sheet also shows where your references' own face and body level land on the chosen scales.

The same spreadsheet comes from **Previous Runs** too (*Export spreadsheet* under the table, one file per ticked run),
built from the raw probe scores the run history keeps, so it works after a later run has reused the job folder. Runs
saved before this version have those scores only if their job folder still holds the run: *Import old runs* (or
opening the tab) adds them then.

</details>

<details><summary>Compare finished runs from any trainer (Score sample folders)</summary>

**Score sample folders** (Previous Runs) compares finished runs from any trainer (ai-toolkit, Fizgig, OneTrainer, this
one) on these scores, in one spreadsheet. Each run is a folder of its sample pictures, sub-folders included:

- a picture whose own name or a folder name below the run folder says `face` is scored for the face, `body` for the
  body, neither for both (the name closest to the file decides);
- its step is the number after `step` in the file name, else the first number of 1 to 9 digits (a 13-digit timestamp
  is skipped), else none; `--step-pattern` takes a regular expression for other names;
- a *baseline* folder holds the base model's renders of the same prompts without a LoRA: its face pictures are the
  face score's zero and its body pictures (4 to 8 seeds) the anchored body score's strangers.

Every picture gets the face (ArcFace), the gold face (AdaFace; `--gold facenet` for FaceNet) and the anchored body
score; a checkpoint's score is its pictures' mean on the likeness scale (the face from the baseline to the face
references' level, stretched and curved by the default span and curve; the anchored body as it is), combined with the
face weight.

The workbook: *Summary* (each run's late checkpoints, from half of the largest step on, its body checkpoint spread,
its best checkpoint, and face, body and combined charts), *By step*, *Pictures* (every raw score), *Chart data*,
*Scale* (the floors, levels, spans, curves, weights and the late step: edit them and every score follows) and *Notes*;
a `.json` with the raw numbers goes next to it, in `output/_compare/`. Without the WebUI:

```
python -m rulztrainer.score_folders --face-refs <folder> --body-refs <folder> --baseline <folder>
    --run "keel5_fb=F:/results/rulz keel5_fb" --run "Fizgig=F:/results/Fizgig" --out likeness_runs.xlsx
```

Five 2,000-step runs (10 checkpoints each, one face and one body picture per checkpoint) take about a minute and a
half on an RTX 5060 Ti once the models are downloaded.

</details>

## Clarity: how sharp the probe pictures are (since 4.106.0)

The face and body scores say who is in a picture, not how good it looks. A LoRA that makes the pictures soft can score
like one that keeps them crisp. **Clarity** is a second number per probe: how sharp the face and body probe pictures
are. It is logged and shown only; it never feeds the combined score, the best checkpoint, a race drop or winner, the
lr control or any other decision.

<details><summary>What Clarity measures</summary>

**What it measures.** One number per saved probe picture, on the CPU in about 20 ms: the variance of the picture's
Laplacian (edges and fine detail) divided by the variance of its grayscale (contrast), times 1000.

- Higher is crisper. The whole picture is measured, not a face box. A picture larger than 1024 x 1024 pixels in area
  is shrunk to that area (Lanczos), never enlarged, so a run that saves its probes at 1024 and one that saves them at
  2048 read alike; the measured area is stored with the number.
- Areas within 5% of each other count as the same size (a body probe at its own size and the same probe shrunk to the
  cap differ by about 1%); runs measured at more different areas are marked "not comparable" instead of compared.
  Prompt-check pictures are left out. It is computed whether or not the face or body score of that probe was skipped.

</details>

<details><summary>Where Clarity is kept and shown</summary>

**Where it is kept.** Each probe record in `likeness.jsonl` gains `face_clarity` and `body_clarity` (the mean over
that probe's pictures), `clarity_seeds` (the number per picture, in seed order) and `clarity_detail` (the raw
Laplacian variance, the contrast and the area per picture). There is no combined clarity: face and body pictures are
on different scales.

With per-person likeness each person's record has its own, and the run's row carries the mean over people. Rows from
older runs and from older rentals have none and show "-".

**Where it shows.** The run page (a Clarity chart with the step-0 value, the base model without the LoRA, dashed as a
reference line; Clarity face and body on the score cards and the probe line), Compare and the race table (a Clarity
column per run or row at matching steps), the run report (a chart and table columns), the likeness spreadsheet and
Fleet (the same two numbers in a run's last probe and in watches).

</details>

<details><summary>The "softer" marker</summary>

**The "softer" marker.** An amber "Softer: Clarity is N% below the crispest" appears on a face or body Clarity that is
under 70% of the best in its comparison set (race rows at one step, Compare runs at matching steps, a run's own
checkpoints), only between pictures measured at the same size.

- Within one run step 0 is never compared: it is the base model without the LoRA, the reference line, not a
  checkpoint. Why 30%: identical twin runs (same settings, trained twice) differed in Clarity by up to about 20%, so
  30% sits above that noise.
- The one real pair behind it is a Krea 2 LoRA on blocks 6-13 that looked soft against the all-blocks run that scored
  the same: it read 0.28 (face) and 0.52 (body) of the all-blocks run. So the 30% rests on one real pair of runs and
  six twin pairs; treat the marker as a prompt to look at the pictures, not as a verdict.

</details>

<details><summary>Measure clarity on old runs</summary>

**Old runs: Measure clarity.** `POST /api/v1/runs/{id}/clarity` (the Measure clarity action on a finished run)
measures the probe pictures that are still in the run's `probes` folder and writes `clarity.jsonl` beside
`likeness.jsonl` (one row per probe). `likeness.jsonl` is never rewritten, history thumbnails are not used (they are
smaller and not comparable), and a picture that is gone shows "-".

Measuring again never loses a number: a picture deleted since the last measure keeps the value it had. It works for
runs trained on this PC and for vast.ai runs downloaded to it (the Fleet's download folder); not for a run still
training, a run on a rental, or one configuration of a race (measure the race itself). Every reader merges the two
files.

</details>

**Limits.** No real training run has produced the fields yet (they were checked on generated pictures only). A video
model measures the selected still, which is not comparable with an image run. Test LoRAs, Score folders, the model
card and the Optimizer app do not show Clarity yet.

A run brought in with Import old runs has a new id, so its folder is not taken as its own and it cannot be measured. A
race measured afterwards shows Clarity in its chart and Softer list; the race table's Clarity column is filled only
while the race trains.

## Likeness-filtered self-training (`selftrain`)

Partway through the steps the LoRA renders the subject over varied prompts; the pictures that pass a quality filter
and look more like the person than the probes do train beside the photos, at a lower weight, for the rest of the run.

It is reward-ranked fine-tuning (RAFT, Dong et al. 2023: sample, rank by a reward, fine-tune on the best) with the
probes' likeness score as the reward, done inside the run: far cheaper than the reward stage below, but it learns only
from the good pictures, not away from the bad ones. At each step of `selftrain_at` (fractions of the steps, `0.5`;
`0.5,0.75` for two rounds):

<details><summary>The four steps of a round</summary>

1. it renders `selftrain_images` (32) pictures with the weight average, cycling through `selftrain_prompts` (empty:
   the reward stage's close-up, upper-body and full-body prompts from the trigger word, the run's or else the first
   dataset's), with the Previews' steps and
   guidance (`sample_steps`, `sample_cfg`) at the largest training resolution, on new seeds each round;
2. leaves out the pictures with several faces, no face (when the face counts), a face the detector is unsure of (below
   0.7) or the frame cuts off, and the ones far blurrier than the round's other pictures (variance of the Laplacian
   below 0.4 x the round's median, at the training resolution; on the face when it is 64 px or larger there, since a
   render's soft background is not blur, else on the whole picture).
   - Renders are compared with renders: real photos carry grain and texture a clean render never has, so against them
     every render looks soft. With the [copy check](#copy-check-copy_check) (on by default with self-training) it also
     leaves out the pictures that copy one of the training photos;
3. scores the rest like the probes (normalized face and body, combined with `face_weight` / `body_weight`) and keeps
   those above both `selftrain_min_likeness` (60) and the probes' current smoothed score, best first, skipping
   near-copies of a kept one (32 px thumbnails correlating above 0.95), up to `selftrain_share` (0.2) of the real
   images (repeats counted);
4. trains on them with their prompt as the caption at `selftrain_weight` (0.5) in place of the last round's pictures,
   at every training resolution they are not upscaled to (region maps from their own face; no person masks).

</details>

<details><summary>Files, limits and the risk of training on its own output</summary>

The pictures, every candidate's scores and why it was left out are in `<job>/selftrain/` (`selftrain.json`); a resumed
run trains on with the last round's pictures. Not with `race_parallel`.

Training a model on its own output can amplify its own artifacts: LoRAs retrained on their outputs over several rounds
lost quality visibly by the third (*Model Collapse in the Self-Consuming Chain of Diffusion Finetuning*, arXiv
2407.17493), which is why the rounds are few, replace each other and stay a small share. The scorer that picks the
pictures is the probes' own, so judge the samples by eye too.

</details>

## Seed soup (`soup_files`, `scripts/soup.py`)

Train the same subject two or three times with different seeds (or keep a race's finalists, their `_best` files), then
average what each changes in the model and save it as one LoRA: the "model soup" of Wortsman et al. (ICML 2022), whose
greedy soup of fine-tuned models beat the best single one. What the runs agree on, likely the likeness, stays; what
each learned on its own fades. Untested on this trainer: compare by eye too.

<details><summary>What is averaged, the rank, the strength and the report</summary>

- **What is averaged** is each layer's weight change (up @ down x alpha / rank; LoKr: kron(w1, w2)), never the
  factors: two runs can reach the same change with entirely different factors. A layer one file does not change counts
  as zero for it.
  - LoRA, LoKr and LoHa files of the same model (ComfyUI, PEFT or LyCORIS keys; a LoHa is read as a rank r squared
    LoRA; a PSOFT run's files are plain LoRA files and soup exactly at rank 0, the soup's metadata does not say
    PSOFT); OFT, DoRA and GLoRA change the weights through the base weights, so they cannot be averaged from the files
    alone.
  - A LoCon file (one that also trains convolutions larger than 1 x 1) is refused, and the message names the file and
    the layer.
  - A file that fits no layer of the run's model stops a probe-picked soup or a noise check before anything renders.
- **Rank** (`soup_rank`, 32): the average of three rank-16 LoRAs has rank up to 48. `0` saves it exactly (LoRA files
  only: the factors side by side); a rank keeps the directions the files share and drops the ones only one has (an
  SVD, the full fine-tune's extraction).
  - A LoKr changes nearly every direction of a layer, so a low rank keeps little of it (16% at rank 32 for two LoKr
    factor-8 files on Krea 2): soup LoKr files at a high rank (128 or more), and watch the energy share the log
    reports; every file is also scored through the same rank, so the comparison stays fair.
- **Strength:** where the files disagree the average is smaller than each of them, so a soup can act like a lower LoRA
  strength. The strength is baked into the saved file.
- **The report** says how much the files agree (the mean cosine between their changes), the soup's size against
  theirs, and the share of the average kept at the rank.

</details>

Two ways to make one (the Train tab's **Seed soup** section has both):

- **Average now** (`python scripts/soup.py a.safetensors b.safetensors --out soup.safetensors --rank 32 [--weights
  2,1] [--strength 1.1]`): every file, at strength 1, no probes; saved as `<job>_soup_plain.safetensors` from the
  WebUI.
- **Picked by the probes** (`soup_files: [a, b, c]` with `steps: 0`; the WebUI's *Pick the soup with the probes*
  switch sets both): Start trains nothing.
  - It probes the base model (the scale's zero), each file alone (the best one also at every `soup_strengths`, 1.0,
    1.15, 1.3, so a soup is never credited for a strength change), then adds the others best-first, each at its best
    strength, keeping it only when the soup's probe score does not drop (the greedy soup), and also scores the plain
    average of all for comparison.
  - Saves `<job>_soup.safetensors` and `soup/soup.json` (every trial's score, agreement and size). Uses the run's
    model, references and probe settings; more `probe_seeds` give a steadier choice.

Seed twins in one run: a race row may set its own `seed`, which gives it its own LoRA initialisation, image order and
noise (the other rows keep sharing theirs); with `race_drop_lowest: false` every twin trains to the end and keeps its
`_best` file.

## Test LoRAs (since 4.4.0)

The **Test LoRAs** tab answers "which of my finished LoRAs is best, and at what strength?". It renders LoRA files from
your own runs side by side on the same prompts and seeds, at several strengths, with the same renderer the run's
probes use, and scores every picture on the trainer's likeness scale. Untested on a real GPU so far: compare by eye
too.

The tab and button names here are the classic UI's (at `/classic`). In the new UI the tester is on the
**Compare** page, under **Test LoRAs**.

<details><summary>Choosing LoRAs, prompts, GPUs, results, export and limits</summary>

- **LoRAs:** tick files from Previous Runs (final, `_best` and step saves found in the run's job folder, or in the
  Fleet downloads folder for a vast.ai run). Runs whose files are gone are listed apart. Every LoRA in one test must
  come from the same base model and LoRA layout (type, targets, blocks, rank); the tab says why when they do not.
  - Every layer in a file is rendered, also those its run's targets and blocks do not name (a fine-tune continued with
    fewer layers has them). Layers the model does not have are left out, and a note on the test says how many. With two
    or more GPUs such a file stops the test instead.
- **Prompts, seeds, strengths:** probe presets or typed prompts, each marked face, body or both (which likeness score
  the picture gets); a seed list; strengths from 0 to 2 (default 0.8, 1.0, 1.2). The size, steps, guidance and
  negative are the first run's sample settings, the same for every LoRA so the grid is fair. Strength scales the
  LoRA's change while rendering; 1.0 is exactly the probes' render, and no file is rewritten. At most 2000 pictures.
- **Seed soups (optional):** average two or more of the ticked LoRA, LoKr or LoHa files into one more contestant
  (exact for LoRA files, the config's rank for LoKr, its square for LoHa; not OFT, DoRA, GLoRA or kohya files, and not
  under a config with DoRA). The soup is saved in the test's folder.
- **Also render without the LoRA** (ticked for a new test): adds one column of the base model alone (strength 0), one
  more picture per prompt and seed. It is what "did this save help at all" is judged against.
- **Also load** (optional): up to four other LoRAs, each at a fixed strength (0 to 2), on in every picture of the test,
  the column without the LoRA included: a detail or style LoRA you will use together with yours. They are added the way
  turbo and sample LoRAs are, and no file is changed.

  The results, exports and PDF name each file, its strength and how many of its layers matched the model; a partial
  match warns, a file that matches nothing stops the test, and OFT, DoRA, combined and GLoRA files are refused. This PC
  and one GPU only for now.

  The scores include these files' effect, so they do not compare with the run's probes. Untested on a real GPU: compare
  with ComfyUI at the same strengths, and expect more VRAM use.
- **Where it runs:** this PC's GPUs (a GPU a training job uses cannot be picked, and the training queue waits while a
  test runs), or a vast.ai instance from the **Run on** list, which renders with the instance's own files and GPUs and
  is downloaded when it ends.
  - Each test runs as its own process (`python -m rulztrainer.loratest run <folder>`), so the WebUI stays responsive
    and a page reload does not stop it. **Stop** finishes the picture in hand and scores what is there.
- **Results:** a grid (rows prompt x seed, columns LoRA x strength) with each picture's combined score, a table of
  column means (face, body, gold, combined), the best strength per LoRA and the winner.
  - Scores use the run's own scale when every LoRA comes from runs with the same face model, body score and gold face
    and the run's recorded scale can be read; otherwise they use the references' own scale and the page says so.
    **Pick** puts a label on that run in Previous Runs; nothing is moved. The picked strength is also remembered for the
    file's ComfyUI info card (see [Using the LoRA in ComfyUI](#using-the-lora-in-comfyui)).
  - **Blind compare** (since 4.17.0) takes two columns (a LoRA at a strength) and shows their pictures of the same
    prompt and seed side by side with the order shuffled and the names hidden; you vote X, Y or Same, and your votes
    and how often each automatic score agreed with you appear under **Your votes** on Previous Runs (see there).
- **Framing, softness, copies:** after scoring, each column also says how many pictures kept the framing their prompt
  asks for (headshot, waist-up, full body), whether it turned soft beside the other columns, and whether a picture
  redraws one of the run's training photos (SSCD; a 99 MB download the first time, and the run's `copy_check` off or
  missing dataset folders mean it is not checked). Each says why when it could not run.
- **Suggested (advice):** under the winner the test names the strength and file it would take: the highest likeness
  among those that kept the framing, are not soft and copy nothing, at the lower strength when two are within 2 points,
  with the counts and what was not checked.

  A strength with a score for fewer than 75 % of the pictures of the best-scored column is passed over. When no save
  beats the model without a LoRA it says that. The winner and the best strengths are still the highest likeness. The
  limits are not yet checked against many real tests.
- **Saved and exported:** each test is kept in `output/_tests/<test id>/` (spec, status, pictures, results) and
  reopens without rendering again. Export writes the grid as JPEG pages (8 x 8 pictures each, with row labels),
  `scores.xlsx` and a PDF report.
- **Limits:** clip models (probes of more than one frame) cannot be tested. Two or more GPUs need plain LoRA or LoKr
  files that cover the same layers. The Renderer loads the whole sampling model on one GPU without block swap, so
  large models may not fit a 16 GB card: use an instance.

</details>

The file format and the instance commands (`rulz_agent.py test-start | test-status | test-stop`,
`rulz_remote.py pull --tests`) are in `docs/lora-test-contract.md`.

### Automatic test when a run ends

**Test the LoRAs when a run ends** is one switch for every run on this PC, off by default (Monitor > *Queue*, or
*Settings* > *This PC* in the new UI). With it on, a run that finishes is tested before the next queued run starts.

This PC only: a vast.ai instance does not test by itself yet. Not yet tried on a real GPU or with a real phone.

<details><summary>What is tested, what is not, and what the queue does meanwhile</summary>

- **What is tested:** the best save, the final one and the 2 newest step saves (each set of weights once; not the later
  saves an earlier run left in the folder of a run you carried on from an older state), at strengths 0.8, 1.0 and 1.2,
  plus one column without a LoRA.

  The prompts are the run's own probe prompts, else its first two sample prompts, else a headshot and a full body
  preset, with two fixed seeds: up to 52 pictures, about 17 to 52 minutes as a rough guess. It runs on the run's first
  training GPU and opens in Test LoRAs like any other test, named *Automatic test: my_lora*. It does not record a
  **Pick**: that stays your choice.
- **The message** names the winner, for example "Winner: the best save at strength 0.80 (combined 61.2)", and the
  suggestion when that is another one, or why nothing is suggested ("Nothing passed: 1 copied a training photo"), or
  says that no save beat the base model.

  It holds the job name, the save, the strength and the score, never a prompt, a picture or a folder. When a test cannot
  start, the error itself is only beside the switch. A channel you set up before this version does not have the two new
  events ticked: tick *An automatic LoRA test finished* and *... failed or could not start* under **Notifications**.
- **Not tested:** video, races, fine-tunes, LoRA Isolation runs (their trigger word exists only while they train), Wan
  2.2 A14B, seed soups and noise checks, runs that did not train on an NVIDIA GPU, and runs that needed block swap or a
  split model and have no **Sampling model** set.

  The test loads the whole model on one GPU, so those would run out of memory: set a Sampling model that fits to have
  them tested. The summary before you start says so, and so does the finished message. Per-person runs and runs a
  workflow started are not tested either, which the finished message says.

  Runs you stopped, failed runs and runs without a saved LoRA are not tested: that is only in the line beside the
  switch. That line always shows the last run, so the next run replaces it. A run that its own patience rule ended early
  is tested.
- **Sleep and shutdown wait** for a test that waits or runs, and it keeps the PC awake as other work does.
- **When something is in the way:** a run or a LoRA test you started by hand, and a Score sample folders run, go first,
  however long they take. While an intruder reduction run has the GPU, the test waits up to 60 minutes and is then
  dropped with a message, so the queue does not wait for ever.

  A test that cannot start is dropped at once, with a message, and is not tried again. **Stop** in Test LoRAs ends a
  running test and the queue goes on. Switching the setting off drops a test that waits.
- **A restarted WebUI** goes on with a test that waits or runs (`output/_autotests.json`). A run that ends while the
  WebUI is closed is not tested. As before, a WebUI restarted with runs waiting and no training going pauses the queue,
  also during a test.

</details>

## Intruder reduction (`python -m rulztrainer.intruders`, experimental, since 4.59.0)

A LoRA learns its subject, but in some layers it also adds whole new directions that nothing in the base model
resembles. The paper behind this ("LoRA vs Full Fine-tuning: An Illusion of Equivalence", Shuttleworth et al., 2024)
calls them intruder dimensions and ties them to forgetting: the model drifts from what it knew.

On a character LoRA that can show as training rooms and outfits leaking into probes, or full-body probes turning into
portraits. This tool finds those directions in a finished LoRA and turns them down. Ported from PEFT 0.22.0's
`reduce_intruder_dimension` (Apache-2.0). Not yet tested on real weights: compare by eye too.

<details><summary>How it works, what it costs and what it refuses</summary>

- **How it finds them:** per layer, the top `top_k` (10) directions of the base weight plus the LoRA's change are
  compared with all of the base weight's own directions; one whose closest match has a cosine below `threshold` (0.5)
  is an intruder. A quick low-rank pass picks the layers that get the full check (on by default; `--no-lowrank` checks
  every layer in full, slower).
- **What it changes:** each intruder is turned down to `lambda` of its size (0.75 by default; 0 removes it). One new
  LoRA per lambda, next to the original: `<file>_intruders-l0.75.safetensors` (with `-k` / `-t` added when top_k or
  threshold are not the defaults). It never overwrites a file.
  - The change is saved exactly: a layer with k intruders gets rank r + k, and layers without any are copied
    unchanged. (PEFT squeezes the result back to rank r, which also drops part of the rest of the change.) The new
    file uses the original's layout (ComfyUI, PEFT, folded, comfy_ab or kohya) and loads in ComfyUI like any LoRA.
- **The cost:** PEFT warns that it "comes at a cost of task accuracy". Here that means some likeness can go with the
  intruders. Try 0.75 first, then 0.5, and compare them with the original in Test LoRAs.
- **What it needs:** the run's `config.yaml` next to the LoRA (or `--config`).
  - The base model is loaded from it the way the run loaded it (its quantization; `--quant` overrides), on the CPU,
    and each layer is checked on its own, so memory is the model plus a few hundred MB. On the CPU a big model takes
    hours; `--device cuda:N` runs the checks on a GPU, only when you pick one. If the run's base model files are no
    longer on this PC, the family's loader fetches them again as a training run would (that can be many GB).
- **What it refuses:** DoRA (no LoRA can hold its change), LoKr, OFT, BOFT, LoHa, GLoRA and other files that are not
  plain LoRAs, PEFT files whose alpha is not their rank (ComfyUI and diffusers read those at different strengths), and
  Wan 2.2 A14B LoRAs (two experts).
- **The report:** how many directions were turned down in how many layers, the layers with the most, and the time
  taken. The new file's metadata (`rulztrainer_intruders`) holds the same numbers.

</details>

In the WebUI, the **Test LoRAs** tab's **Intruder reduction** section picks a LoRA of a run on this PC and runs the
tool in the background (CPU by default; a GPU that a training job or a test uses cannot be picked).

It shows the progress, and **Test in LoRA tester** fills the tester's form with the original and the new files at
strength 1.0 and a face and a body prompt. This works for every file layout, kohya files (SDXL, Anima) included: the
tester fits its slots to each file's ranks, so the layers with directions added load as they are.

From the command line, in the trainer's folder: `python -m rulztrainer.intruders <lora> --lambda 0.75 0.5 [--top-k 10]
[--threshold 0.5] [--no-lowrank] [--device cpu|cuda:N] [--config <run>/config.yaml] [--quant <fmt>] [--status
<file>.json]`.

## Post-hoc EMA (`scripts/posthoc_ema.py`)

`lora_ema` averages the LoRA while it trains, with a decay chosen before the run. Post-hoc EMA (musubi-tuner's
`lora_post_hoc_ema.py`) makes the same kind of average afterwards from the step checkpoints the run kept. You can then
try a few decays on finished files and keep the one you like. Untested on this trainer: compare by eye or with the
probes.

<details><summary>Order, the two averaging methods, rank and report</summary>

- **Order:** the files go in step order, from their `ss_steps` metadata or the `_NNNNNN` in the name (else
  modification time). Two files of the same step are refused, since that means two runs got mixed up.
- **Power (EDM2)** (`--sigma_rel`, above 0 and below 0.288, usually 0.05 to 0.2; the WebUI's default, at 0.15): Karras
  et al.'s power-function average, which weighs every training step by its step number to a power.
  - Smaller leans harder on the last steps. Each checkpoint stands for the steps since the one before it, so uneven
    save intervals are weighed by the steps they cover, and the weights do not depend on how many checkpoints there
    are. At 0.15, 4 checkpoints weigh 0%, 6%, 25% and 69%; over 12 the last four weigh 11%, 17%, 23% and 32%.
- **Decay per checkpoint** (`--beta`, 0.95 default as in musubi-tuner; the WebUI's starts at 0.5): avg = beta x avg +
  (1 - beta) x next, oldest first. The oldest file starts out as the whole average, so with few checkpoints a high
  decay leans on it: 0.9 over 4 checkpoints leaves 73% on the oldest, and over 10 still about 39%.
  - A high decay suits 20 checkpoints or more; 0.5 leans on the last two or three. `--beta2` slides the decay in a
    straight line from `--beta` to `--beta2` over the files.
- **What is averaged** is each layer's weight change, as in the [seed soup](#seed-soup-soup_files-scriptssouppy), not
  the factors (musubi-tuner averages the up and down matrices as they are, which is not the average of their
  products).
  - The result is saved at the inputs' rank, which keeps nearly all of it for checkpoints of one run (the report's
    "kept" share). `--rank 0` saves it exactly, at the sum of the inputs' ranks. LoRA and LoKr files; not OFT, DoRA
    or LoCon.
    The newest file's metadata (base model, config) is kept.
- **The report** gives each file's weight and the step the average sits near (the weighted mean step).

</details>

`python scripts/posthoc_ema.py output/cat/cat_*.safetensors --out cat_ema.safetensors --sigma_rel 0.15` (or
`--beta 0.5`). In the WebUI, the Train tab's **Post-hoc EMA** section has *Use this job's checkpoints* (the
`<job>_<step>` files in the job's folder) and *Average now*, which saves `<job>_posthoc_ema_<setting>.safetensors`
there. `keep_checkpoints` limits how far back it can reach.

## Gold face scorer (`face_gold`)

The probes judge the face with ArcFace, and three things train against ArcFace too: the reward stage, the identity
loss on its `arcface` backend and identity alignment (`id_align`).

With the default `face_model: buffalo_l` it is the very same network; with `antelopev2` the probes use ArcFace R100
and the identity loss and `id_align` stay on R50, a close relative. They can raise the ArcFace score without the face
looking more like the person, the same trap as a reward model in RLHF: the score a run is judged by should not be the
one it optimizes. `face_gold` adds a second recognizer that nothing trains on.

Since 3.14.0 it is **AdaFace ViT-Base** (CVLface, trained on WebFace4M; downloaded once to `models/adaface/`, about
460 MB, from a pinned commit of `minchul/cvlface_adaface_vit_base_webface4m` and checked by SHA-256; weights for
non-commercial research use, as InsightFace's ArcFace models are). Before 3.14.0 it was FaceNet (InceptionResnetV1,
VGGFace2, the identity loss's `facenet` backend, about 110 MB), which stays a choice:

<details><summary>When it runs, what it decides and what is logged</summary>

- **When:** `auto` (the default) turns AdaFace on when the run, or any race configuration, trains against ArcFace, and
  for the probe noise check; `adaface` or `facenet` always; `off` never. Nothing trains on AdaFace, so it stays on
  when a configuration trains on FaceNet (`id_loss_backend: facenet`); FaceNet as the gold scorer stays off then, and
  `face_gold: facenet` with that backend is refused. A race uses one gold recognizer for all its rows.
- **What:** every probe face, at the landmarks InsightFace found, is embedded by the gold recognizer too (AdaFace: the
  face and its mirror image) and compared with its own embeddings of the face references. It has its own scale: the
  step-0 probe is its zero and the references' typical best match among themselves (the cut-off faces left out) its
  100, stretched and curved like the face's.
  - About 0.2 s per probe face on the CPU (AdaFace a little more, a fraction of a second on the GPU).
- **Decisions:** with `face_gold_select` (the default) the gold face takes ArcFace's place in the combined score that
  keeps the best checkpoint (and the best face checkpoint), stops early, steps up the resolution, vetoes the identity
  loss and ranks a race, paired drops included. The lr control and the face/body curriculum keep ArcFace, and so does
  self-training's bar (its pictures are scored with ArcFace). Off: the gold face is only logged.
- **Records:** `likeness.jsonl` keeps both: `gold`, `gold_ema`, `gold_norm`, `gold_norm_ema`, `gold_seeds`,
  `gold_norm_seeds`, `gold_select`, and `arc_combined_ema` (the combined score with ArcFace's face); `combined*` hold
  the combination the decisions read; `gold_name` says which recognizer it was (`adaface` / `facenet`; a record
  without it is from before 3.14.0, FaceNet).
  - Each probe logs a "Gold face (AdaFace)" line with the gap to ArcFace, and the Monitor draws it as a dashed "face
    (AdaFace)" line.
- **Warning:** in the reward stage, once ArcFace's smoothed face runs more than max(10, 3 x `likeness_noise_band`)
  points further ahead of the gold face than when the stage started, the log warns that the reward may be gaming
  ArcFace (once).
- **Noise:** the noise check reports the gold face (`gold`, and `combined_gold` with the body) next to ArcFace's, with
  `suggested_noise_band_gold` for a run the gold face decides; `likeness_stats` reads `gold_norm_seeds` as well.

</details>

<details><summary>Why AdaFace: the measurements</summary>

Why AdaFace: on 2,940 saved probe renders of 10 runs (Krea 2 LoRAs, a fine-tune, MiniMax-H3-Image) and two people's
photos, all three recognizers scored on the same InsightFace landmarks:

| | Two people's photos apart (d') | Trained renders above the base model's (AUC) | Probe steps ranked steadier than FaceNet | Headshot gain kept on body-shot faces |
| --- | --- | --- | --- | --- |
| ArcFace (the probes' face) | 6.4 / 5.7 | **0.81** | 6 of 10 runs | 76% |
| AdaFace (gold since 3.14.0) | **6.6 / 6.1** | 0.74 | 8 of 10 runs | **88%** |
| FaceNet (gold before) | 4.9 / 2.2 | 0.77 | | 71% |

AdaFace tells people apart as well as ArcFace and holds up on small faces, where FaceNet confused one person's photos
with the other's; ArcFace sees training progress best, so it stays the probes' face.

Whether either agrees with people on which checkpoint looks most like the person is not measured here (Fizgig reports
AdaFace's best epochs matched its developer's picks on MiniMax-H3-Image runs), and with 4 to 8 probe seeds none of the
three picked a best step that held when the seeds were resampled.

</details>

## Probes on a second GPU (`probe_async`)

With one GPU training and the other idle (`multi_gpu: off`, which block swap also implies), `probe_async: true` starts
a second Python process that loads a copy of the sampling model (`sample_model_path`, else the training base, with the
same LoRA slots, the turbo/sampling LoRAs and a VAE) on the other GPU (`probe_device`, default: the first of `devices`
that is not the training GPU).

Before each probe the trainer sends it the LoRA's weights (the `lora_ema` average if on; a few MB) and keeps training;
the probe is scored and acted on when it comes back, at most `probe_every` steps later. One probe renders at a time:
if the next is due before the last is in, training waits for it.

<details><summary>What happens on which GPU</summary>

- **Decisions land late.** Best checkpoint, early stop, lr control, face bias and curriculum act when the probe is
  scored. A best checkpoint still saves exactly the weights that were scored, not training's newer ones. The log shows
  "(121.4s on cuda:0, in at step 142)".
- **The step-0 baseline** renders on the probe GPU while training starts (its model loads there in the meantime);
  **the final probe** renders on the training GPU, which is idle by then and usually the faster card.
- **A separate process, not a thread**: in one process the training loop and the renders take turns at Python's
  interpreter lock, which made training 8–35% slower than ordinary probes in tests.
- **Not used** in a configuration race, a fine-tune or with `multi_gpu` other than `off` (the reason is logged). If
  the probe process fails (e.g. out of memory), probes go back to the training GPU with a warning; its log is
  `probe_worker.log` in the job folder.

</details>

<details><summary>Measured speed</summary>

Measured on Qwen 2.1 int8 at 0.5 MP, training on an RTX 5060 Ti, probes on an RTX 4060 Ti (which renders them about
1.8x slower), from start to finish:

| probes | ordinary | `probe_async` |
|---|---|---|
| 1 seed, 512 px, every 20 steps, 100 steps | 307 s | 276 s (-10%) |
| 3 seeds, 1024 px, every 80 steps, 320 steps | 991 s | 749 s (-24%) |

It saves the most when one probe on the second GPU finishes in less time than `probe_every` training steps take; with
3 seeds at 1024 px every 20 steps it was 28% slower (training waited for each probe). Off by default.

</details>

### More jobs on the second GPU (`sample_async`, `maps_async`, `sweep_async`, since 3.43.0)

**Run on real GPUs since 3.43.1** (FIBO 2 on 2× RTX 5090: probes, maps and sweeps on the second card; in 3.43.0 maps
and sweeps never started there). Four independent switches, all off by default, any combination, all on the same
second GPU (`probe_device`) and the same single process. Each moves one kind of job that otherwise pauses training;
with a switch off that job runs on the training GPU as before.

| Switch (Likeness section) | What it moves | What acts late |
|---|---|---|
| `probe_async` | the likeness probes (above) | best checkpoint, early stop, lr control, curriculum |
| `sample_async` | the in-loop sample rounds (`sample_prompts` every `sample_every`) | nothing acts on samples; the pictures and the sample scores appear when the round is in, up to `sample_every` steps later |
| `maps_async` | the [training maps](#training-maps-training_maps) captures | nothing acts on maps; the capture is recorded (`maps.jsonl`, the Training maps tab) when it is in |
| `sweep_async` | the [region sweeps](#region-sweeps-and-held-out-photos-experimental) (the held-out photos too) | the held-out best checkpoint, `holdout_patience`'s stop and region steering, when the sweep is recorded |

<details><summary>How the second GPU works</summary>

- **What it is doing now** (since 3.45.0). The Monitor shows a **Second GPU** tile beside the GPU tiles while a run
  uses one: *Loading models*, the job it is on (*Likeness probe*, *Samples*, *Region sweep*, *Training maps*) with the
  step whose weights it reads and how long it has run, the next job queued, and how many of each it has done; then
  *Waiting for work*, and at the end *Stopped*, or *Failed* when everything went back to the training GPU.
  - It is written to `status.json` as `second_gpu` and refreshed as the run trains (at most twice a second).
- **The weights each job reads.** At the step a job is due, the trainer takes the LoRA as it stands (the `lora_ema`
  average if on) and keeps it with the job; the process reads exactly that state, and the schedule moves on at once,
  so the next job is due one interval later, not again at once.
  - One job of each kind is out at a time: if the next is due before the last is in, training waits for it. A result
    is recorded when it comes back ("Region sweep at step 400 (read on cuda:1, in at step 421)").
  - The held-out best checkpoint saves the weights that were swept, not training's newer ones. The first sweep and the
    step-0 maps are queued at the start; training starts once they are queued, which waits for the second GPU's models
    to finish loading.
- **Samples.** A round's pictures are written under that step's name where they always are (`samples/`), so the
  Monitor and the run report find them as usual. **Kept on the training GPU:** the samples before training
  (`sample_before_training`) and the final samples at the end.
  - A round still out at the end is in before the final samples. With a remote helper (`remote_render`) connected,
    `sample_async` takes precedence for samples, as the process does for probes: a run uses one or the other for a
    kind of job.
- **Final jobs.** The last step's sweep and maps are queued on the second GPU too; training ends only once they are
  in, and they are recorded before the final save.
- **Two models.** Probes and samples use the **sampling model** (`sample_model_path`, else the training base, with the
  sampling LoRAs on). Maps and sweeps use the **model you train**: the training base with the same quantization
  (`int8` / `nvfp4`), the same LoRA slots (targets, blocks, rank, kind) and the training adapter, if the run has one,
  with the sampling LoRAs off.
  - Without `sample_model_path` one model serves both (the sampling LoRAs switched on and off between jobs). With it,
    and with maps or sweeps on, a second model is loaded beside the sampling one: **the second GPU then holds two
    models**, about one more copy of the base. If the training copy does not fit or fails to load, one warning is
    logged, maps and sweeps run on the training GPU as before, and probes and samples keep using the second GPU.
- **What it cannot mirror** of the training model: `torch.compile`, block swap, activation offload and gradient
  checkpointing (the second GPU reads eagerly with the whole model resident, so the numbers differ by rounding only; a
  model too big for the second GPU fails to load and falls back as above).
- **If the process fails** (an error, a closed connection, out of memory) it is closed with one warning and everything
  goes back to the training GPU, probes included.
  - A sample round, sweep or map capture it had not finished is read again on the training GPU from the LoRA state it
    was queued with (an answer that had already come is used as it is); readings from then on come from another GPU
    than the earlier ones, so a small step in a curve at that point is rounding.
  - A probe still out is lost, with a log line naming its step. A sweep or capture that fails in itself (a parts map
    that does not fit its picture) turns that analysis off, as it does without the second GPU, and the process goes
    on.

</details>

<details><summary>Splitting a sweep between both GPUs (never run on real GPUs yet), and which job goes first</summary>

- **Splitting a sweep with the training GPU: `sweep_split`** (since 3.50.0, **never run on real GPUs yet**, off by
  default, needs `sweep_async`; the switch is *Split the region sweeps with the training GPU*). On a big dataset one
  sweep takes longer than the sweep interval, so training waits for the last sweep when the next is due.
  - With the switch on, each sweep's pictures are divided: the second GPU reads as many as fit before the next sweep
    is due, and the training GPU reads the rest at once, between steps, with the same weight average that was sent.
    The two parts are merged into one sweep row (the numbers are the same as an unsplit sweep apart from GPU rounding:
    every picture's noise is its own).
  - The split is sized without extra settings: the seconds per picture on each GPU come from the run's own sweeps, the
    budget is 0.8 of the sweep interval in steps times the recent seconds per step, less the second GPU's time on
    probes, samples and maps; the held-out pictures always go to the second GPU (so a picture never changes GPU
    between sweeps and fakes a held-out best), and the training pictures cross over in a fixed order.
  - If the second GPU keeps up, nothing is read on the training GPU and training never pauses. If training still had
    to wait for the last sweep, the budget shrinks by that overrun for the later sweeps. The first sweep and the last
    one (training ends after it) are split by the two GPUs' speed, half each before anything is measured.
  - The log line reads *Region sweep at step 400 (30 on cuda:1 in 41.0s, 12 here in 18.5s)* and the Monitor's sweep
    status carries the split. If the second GPU fails, its part is read again on the training GPU and merged with the
    part already read.
- **Probes go first** (since 3.50.0, with or without `sweep_split`): the second GPU reads a sweep one picture at a
  time and runs a probe or sample round that arrives in between before the next picture, so a long sweep no longer
  holds the probes back. Each job's answer carries its id, so answers may come back in any order.

</details>

- **Not used** in a configuration race, a fine-tune or with `multi_gpu` other than `off`, or with one GPU (the reason
  is logged). The process's log is `probe_worker.log` in the job folder.

A run on a vast.ai instance has no second GPU to use; it can hand its renders to your own PC instead: see [Samples and
probes on your PC](#samples-and-probes-on-your-pc-remote_render).

## Samples and probes on your PC (`remote_render`)

A run on a vast.ai instance can hand its sample pictures and likeness probes to a GPU in your own PC. A helper on your
PC connects to the instance over ssh, renders each round with the trainer's own renderer (the same code, so the
pictures are the ones the instance would have made) and sends the pictures back.

Training does not pause for rendering, and it never waits on your PC: when the helper is slow, gone, failing or on
different code, the instance renders that round itself, as it does without a helper.

Probes are scored and acted on when they come back, at most one probe interval late, the same as with
[`probe_async`](#probes-on-a-second-gpu-probe_async); a best checkpoint still saves exactly the weights that were
scored.

The names below are the classic UI's (at `/classic`). In the new UI the instances are on the **GPUs** page, with
**Render on this PC** in an instance's menu.

**How to use it**

1. Open the Fleet tab of the WebUI **on your PC**, not the one on the instance.
2. On the instance's card, pick a GPU (or several) and turn on **Render on this PC**. Turning it on lets the helper
   use those GPUs until you turn it off or close the WebUI.
3. Keep the local WebUI open for the length of the run: the helper ends when it closes. The card's status line says
   what the helper is doing (preparing, ready, rendering, not ready) and how long the last render took.

<details><summary>Several GPUs (never run on real GPUs yet)</summary>

**Several GPUs** (since 3.52.0, **never run on real GPUs yet**): pick more than one GPU in the card's GPU list and
each round's pictures are split between them. The helper loads the model once on every chosen GPU, one after another,
in a worker process per GPU; it fetches each round's LoRA once and deals the pictures out:

- **Probes** go to the GPUs in a fixed split (equal parts, the same every round), because two kinds of card can make
  slightly different pictures and a probe's score should not jump when it moves to another card.
- **Samples** are split by how fast each GPU has been (seconds per pixel-step, measured from each GPU's second render
  on; every GPU gets at least one picture so its speed stays measured).
- The pictures go back to the instance in their own order, and the round counts as one round for the deadline.
- **A GPU that fails** (out of memory, a crash, no answer in time) is left out for the rest of the run and the status
  line names it; its pictures go to the other GPUs once, if that can still finish before the round's deadline.
  Otherwise, or if the second try fails too, the round fails and the instance renders it, as with one GPU.
  - A GPU that cannot load the model is skipped: the helper is ready when at least one GPU loaded. If every GPU is
    dropped, the helper stops its heartbeat (so the instance stops handing it rounds) and loads the model on all of
    them again.
- With **one GPU** nothing changes: the model renders inside the helper as before.

</details>

`remote_render: auto` (the default) uses a helper when one is ready and does nothing when there is none. `off` always
renders on the instance. A trainer running on Windows never uses it.

<details><summary>What renders where</summary>

**What renders where**

- **Step 0** (the baseline probe and samples) renders on the instance. That also tells it how long a render takes, so
  a kind of picture is handed out only after the instance has timed one render of it.
- **The first probe handed out is a shadow round**: the helper and the instance both render it, the instance's scores
  drive the decisions, and the log compares the two. If the face scores differ by more than `likeness_noise_band` (2
  points when it is 0), probes stay on the instance for the rest of the run; samples carry on with the helper. The
  helper's shadow pictures are kept in `remote_render/shadow/` in the job folder.
- **Later samples and probes** go to the helper. At most 2 sample rounds are out at once; a third renders on the
  instance. Before the final samples, the trainer waits for the sample rounds still out, as long as the helper is
  alive and inside their deadlines.
- **The final samples and the final probe** render on the instance.
- **Samples you ask for with *Sample now*** go to the helper as well, but not in a run with *Sample every N* at 0: it
  sends the helper no sample prompts, so they render on the instance.

</details>

<details><summary>When the instance renders a round itself</summary>

**When the instance renders a round itself**

- A round has a deadline of the larger of 90 s and 3 times what the instance itself took for that many pictures; the
  first round after the helper is ready gets twice that, because its first renders warm up. A probe round gets at
  least 1.5 times the time between the last two probe steps, so it has until about the next probe. When the deadline
  passes, the instance takes the round back and renders it.
- The helper writes a heartbeat every few seconds; one older than 30 s counts as gone (a sleeping PC goes stale), and
  its rounds are taken back.
- Two misses or errors in a row end delegation for the rest of the run (the log says so).
- If the instance's code or render settings differ from your PC's, the helper reports **Not ready** and nothing is
  sent to it. Both installs must be the same RulzTrainer version.

</details>

<details><summary>Distilled sampling models and model files</summary>

**A distilled sampling model.** The card's **Sampling model (samples only)** and **Quant (samples only)** apply to
samples only. Probes must render the run's own recipe on both sides, so with a local override the helper takes samples
and the instance keeps the probes. To render probes with a distilled model as well, set `sample_model_path` in the run
itself (see [Sampling with a different model](#sampling-with-a-different-model)).

**Models.** The helper needs the run's model files on your PC, and does not need the text encoder: the instance sends
the text embeds of the prompts once.

A file the instance downloaded from Hugging Face is downloaded on your PC the same way; any other file is matched by
name and size under the models folder. If one is missing, the card says **Not ready** and lists what is missing. The
GPU needs to hold the model without block swap; a card that cannot is reported as not ready with the reason.

</details>

**Not used** in a configuration race, a fine-tune or with `multi_gpu` other than `off`, the same as `probe_async`, and
never together with it for probes: while a helper is ready the probe goes to the helper. The protocol and file layout
are in [docs/remote-render-contract.md](docs/remote-render-contract.md).

**Not yet tested on a real instance or GPU.** The tests cover the instance side, the bridge and the helper with fake
renderers and connections; no run has used a real vast.ai instance or a real render yet.

## Copy check (`copy_check`)

A LoRA trained on a few photos can learn to redraw one of them: the same pose, outfit and background. Self-training
would then feed that copy back in and teach the photo again rather than the person in a new scene. The copy check
compares pictures with the training photos using SSCD (Pizzi et al., CVPR 2022), the copy detector diffusion
memorization studies use (Somepalli et al. 2023 read a cosine above 0.5 as a likely partial copy):

<details><summary>Model, score, limits and when it runs</summary>

- **Model:** `sscd_disc_mixup` (TorchScript, about 99 MB, downloaded once to `models/sscd/`; MIT), the whole picture
  squeezed to 320 x 320. About 40 ms per picture on a GPU (the face scorer's), 0.2 s on the CPU. On this machine a
  flipped copy of a photo scored 0.94, a 512 px crop of one 0.54-0.56, unrelated renders about 0.
- **Score:** a picture's best cosine against the training photos (each photo once, whatever its resolutions). The
  photos' own typical best match among themselves (the median, as `reference_ceiling` for likeness) is the baseline: a
  single shoot in one room already matches itself highly, and a render that looks like one more photo from it is no
  copy.
- **Self-training:** a picture above `copy_max` (0.5), raised to the baseline + 0.1 when that is higher, is left out
  as "copies a photo", after the quality filter and before the likeness bar. `selftrain.json` keeps each candidate's
  `copy` and `copy_of` and the round's `copy_limit`.
- **Probes:** each probe logs its closest training photo ("Copy check step N: closest training photo 0.42
  (step000400_body_0.png to 17.jpg) | the photos among themselves 0.31 | copy limit 0.50"), and `likeness.jsonl` keeps
  `copy`, `copy_of` and `copy_baseline`; the Monitor's probe line shows `copy`. It decides nothing.
- **Near-duplicate photos:** before training, unless `copy_check` is `off`, any two training photos that match each
  other above the limit are named in the log and on the Monitor.
  - Such a pair is trained about twice as often as one photo, and the median baseline does not show it. It only warns:
    remove one photo of the pair and start again. On one set, every probe above the limit across 18 logs matched one
    of its two near-duplicate pairs; that is one set, so treat it as a lead.
- **When:** `auto` (the default) with self-training (in a race: when any configuration self-trains; the gate only
  applies to those that do), `on` for any run with probes, `off` never. Not in the noise check or a seed soup. The
  near-duplicate check runs at both `auto` and `on`, so `auto` downloads the model on any run with two or more photos.

</details>

No study calibrates SSCD on DiT LoRA renders of people, so the limit is the literature's partial-copy threshold read
against your photos' own baseline; check a few left-out pictures by eye and raise `copy_max` if they are not copies.

## Probe noise check (`noise_files`)

A probe renders a few seeds and averages their scores, so part of every score is the seeds' luck: one seed's face is
turned away, another's is close to a reference photo. How big that luck is decides how far apart two probe scores must
be before the difference means anything, and nobody has measured it for diffusion renders.

`noise_files` (one or more finished LoRA files; a mid-run checkpoint and the best one of the same run is the useful
pair) with `steps: 0` trains nothing: it probes the base model (the normalized scale's zero) and then each file at
`noise_seeds` (16) seeds, the same seeds for every file, and writes `noise/noise.json`:

<details><summary>What it reports</summary>

- **sigma**: how far one seed's score strays from the file's mean (per kind: face, body, combined; normalized points);
- **rho**: how alike two files score on the same seed. Probes on shared seeds are paired, so what matters when two are
  compared is the spread of their per-seed differences, **sd_diff** = sigma x sqrt(2 (1 - rho)), smaller than the
  scores' own spread when rho is above 0 (with one file there is no rho, and sd_diff is taken as sigma x 1.41);
- **seeds_needed**: the probe seeds a probe needs to tell two of these LoRA files apart at a 3, 5 or 8 point gap
  (one-sided, 90% confidence, 80% power). Comparing settings, as a race does, adds training noise that more probe
  seeds do not lower (see `race_drop_margin`);
- **suggested_noise_band**: a `likeness_noise_band` for the run's `probe_seeds` and `probe_ema` (one standard
  deviation of the change between two smoothed probes of one run when nothing changed).

</details>

It uses the run's model, references and probe settings; each seed costs a face and a body render per file. The WebUI's
**Probe noise check** section (Train tab) takes the files and runs it on Start.
`python -m rulztrainer.likeness_stats <job folder>` gives the same numbers, as an upper bound, from any run's own
probes when they have 2 or more seeds.

## Probe prompt presets and the prompt check

**New in 3.2.0.** The check itself was set and verified on the probe renders of real runs (the table in
[docs/experimental-test-results.md](docs/experimental-test-results.md)); the two settings that act on it,
`likeness_best_min_kept` and `race_drop_drift`, are unit-tested only and have not decided a real run yet.

A LoRA that overtrains on its photos' framing stops following the prompt: a full-body prompt comes back as a
head-and-shoulders portrait. The likeness scores do not see that, since a closer face scores no worse. The **prompt
check** does. It reads the framing of every probe render from what the scorers already find in it, the face scorer's
face boxes and the body scorer's pose landmarks, and sorts the render into one of three frames:

| Frame | What the render shows |
| --- | --- |
| `headshot` | a close face: the largest face is at least 34% of the picture's height, with at most one face height of picture below its chin |
| `full` | the body at least down to the hips (both hips in the picture), with a face of at most 24% of the height |
| `upper` | in between: waist-up, bust |

<details><summary>How the frames are told apart</summary>

A big face with more than one face height of picture below the chin is `upper` (since 4.73.0): a headshot prompt that
comes back chest-up has the chest in frame.

- Measured on a race's face probes ("a close-up headshot"), the space below the chin was 0.30 to 0.95 face heights on
  every head-and-shoulders render and 1.01 to 1.73 on every chest-up one, and the base model's headshots of 111
  earlier runs on a dozen model families never went over 0.76. Before 4.73.0 the face's size alone decided, so
  chest-up renders still counted as headshots.
- The space below the chin is kept per render in `likeness.jsonl` (`prompt_check`, `below`). The dataset check counts
  photos by the same rule.

`full` does not ask for the feet.

The models draw a "full body" prompt from head to thigh as often as from head to toe, and knees and ankles come and go
with the pose, so they would report drift where the framing has not changed.

A second face at least half as tall as the largest never keeps a one-person prompt. Without a body scorer the face's
size alone decides, without a face scorer the hips do; a render with neither a face nor a pose counts as unclear.

</details>

<details><summary>How drift is counted</summary>

**Drift is counted against the base model, not against the words.** The step-0 probe of the same prompt and seed is
the reference. A render that showed its prompt's frame at step 0 and does not now has *drifted*. A seed the base model
itself got wrong is left out, so a prompt the base model ignores cannot count against the LoRA. With `probe_at_start`
off there is no reference and the count is kept / not kept. The log says, per probe:

```
Prompt check step 1400: face probe 8/8 kept; body probe 2/8 kept (6 drifted) | drift 75% (the body probe, the one that drifted most)
```

The **drift share** is that of the prompt that drifted most, not of all renders pooled: a face probe that stays a
headshot must not halve the drift of a body probe that has turned into portraits. `likeness.jsonl` keeps the counts
per prompt (`prompt_check`), the Monitor shows the kept share next to the scores (`on-prompt 25%`), and the race table
has an *Off-prompt now* column.

</details>

**What each probe should show** (`probe_face_expect`, `probe_body_expect`; Train tab, under the probe prompts): empty
guesses from the prompt's words (full-body, head to toe, waist-up, headshot, close-up...), `none` switches the check
off for that probe, or name the frame. A prompt whose frame is not known is not read and costs nothing. The check adds
a face detection per body render, and a pose detection where the body score has not found the pose already: at most about
0.3 s a render on a CPU, less on a GPU.

<details><summary>Preset prompts for a character LoRA</summary>

**Preset prompts for a character LoRA.** The Train tab has a preset list beside each probe prompt. Picking one writes
the prompt into the field with your trigger word and the **subject** (`probe_subject`, a few words such as "a young
woman with long dark brown hair"; empty = the first dataset row's *Class* from LoRA Isolation, else "a person") and
sets what it should show. The prompt stays editable.

| Preset | Probe | Shows |
| --- | --- | --- |
| `portrait_plain` Portrait, plain background (classic) | face | headshot |
| `standing_plain` Standing, plain background (classic) | body | full |
| `headshot_neutral` Headshot, neutral, studio | face | headshot |
| `headshot_outdoor` Headshot, three-quarter view, outdoors | face | headshot |
| `full_studio` Full body, standing, studio | body | full |
| `full_walking` Full body, walking outdoors | body | full |
| `full_sitting` Full body, sitting indoors | body | full |
| `upper_cafe` Waist-up, at a cafe table | body | upper |

The two classic ones are the identity recipe's prompts, unchanged. The others are long natural-language prompts, the
way the current models are captioned, and name plain everyday clothes. Changing a probe prompt changes what the
likeness score measures, so keep one pair for runs you want to compare.

</details>

<details><summary>Presets of your own</summary>

**Presets of your own** (since 3.25.0). The bookmark button beside each preset list saves the probe prompt in the box
above as a preset of your own, under a name you give it, with what it should show.

- The trigger word (as a whole word) and the subject in it are saved as placeholders, so picking it in a later run
  writes that run's own; the dialog shows what is saved. Your presets follow the built-in ones, marked *(yours)*, and
  the delete button beside the list removes the picked one (the prompt it wrote stays in the box).
- Saving under a name the list already has replaces it. They are kept in `configs/probe_presets.json` on the machine
  running the WebUI, so every browser sees the same list; a page opened before a preset was saved lists it after a
  reload. Extra prompts to check (`probe_checks`) offer the built-in presets only.

</details>

<details><summary>Extra prompts to check (probe_checks)</summary>

**Extra prompts to check (`probe_checks`).** Presets (or prompts of your own) rendered at every probe and read by the
check, **without entering the likeness score**, so its scale stays as it is. They cover poses and framings the two
likeness prompts do not: a LoRA can keep a sitting full-body prompt and lose a walking one.

Each costs `probe_check_seeds` (4) renders per probe, on the first of the probe seeds. In the config file an entry is
a preset key or a mapping:

```yaml
probe_subject: a young woman with long dark brown hair
probe_checks:
  - full_walking
  - upper_cafe
  - {name: beach, prompt: "tok, a full-body photo of a woman on a beach", expect: full, kind: body}
probe_check_seeds: 4
```

`kind` is the probe it renders like (`face`: square, `body`: 2:3 portrait). The images are saved with the probes as
`step000600_check-full_walking_0.png`. The copy check keeps reading the likeness renders alone.

</details>

**Acting on it (both experimental, off by default, unit-tested only):**

- **`likeness_best_min_kept`** (0 = off; try 0.5): a probe at which less than this share of the renders keep their
  frame cannot set a new best checkpoint, overall, face or body. It was added because the best landed late on a body
  score taken from the 2 renders of 8 that still showed a body.
- **`race_drop_drift`** (0 = off; try 0.5) with `race_drop_drift_probes` (2): in a [configuration
  race](#configuration-race-race), a configuration whose drift share is at or over the threshold for that many of its
  own probes in a row leaves at the end of the round. The last one never leaves; when every one left is over it, the
  least drifted stays. A dropped one cannot win on an earlier best score. Not in a relay race.

<details><summary>Racing seeds for prompt adherence</summary>

**Racing seeds for prompt adherence.** How well a LoRA keeps following the prompt turned out to depend on the training
seed: with nothing else changed, one seed lost every full-body render by step 1600 and another kept all eight.

To let the trainer choose, race seeds (`race_configs: [{name: s1, seed: 1}, {name: s2, seed: 2}]`), turn
`race_drop_lowest` off (score gaps between seeds are mostly noise) and set `race_drop_drift: 0.5`. The drift showed
late in those runs (from step 1200 of 2000), so expect the race to cost most of a second run.

</details>

**Limits.** The check sees framing and the number of faces. It does not see clothing, setting, pose or expression. Its
thresholds come from one model family and one dataset. With 1 probe seed a prompt's drift is 0 or 100%: use 4 or more
`probe_seeds` before acting on it.

## Likeness reward fine-tuning (`reward_steps`)

An optional second stage after the regular steps that trains on likeness itself, after Flow-GRPO (Liu et al., NeurIPS
2025), the online reinforcement-learning recipe for flow-matching models. Regular training teaches the LoRA to rebuild
the training photos; this stage asks, over prompts the photos never had, which of the LoRA's own pictures look most
like the person. Each reward step:

<details><summary>What each reward step does</summary>

1. renders `reward_group` (4) pictures of one prompt from different seeds with a stochastic sampler: the usual sampler
   turned into an SDE with the same marginals (Flow-GRPO's step, noise level `reward_noise` 0.7), so every denoising
   move is a Gaussian with a known probability.
   - Steps and guidance are the probes' (`reward_sample_steps` 0 = `probe_steps`, `probe_cfg`), with the turbo LoRA
     the probes use, at `reward_size` (0 = `probe_size`; square, a full-body prompt 2:3);
2. scores each with the probes' scorers on their scale, uncurved (0 = a stranger, 1 = the scale's 100, which with the
   default span of 1.35 puts the references themselves at about 0.74; a missing face counts -1), each part kept within
   -0.5 .. 1.5, combined with `face_weight` / `body_weight`.
   - Far below a stranger says nothing about likeness: it is a body in a coat against unclothed body references, or an
     upper-body shot against full-body ones.
   - Uncapped, such a body score (its scale several times narrower than the face's) picked each group's winner, so the
     stage learned to look like the reference photos rather than the person.
   - When half the first round's body scores are capped, the log says so: reward prompts like the body references (or
     `body_weight` 0) make the body count again;
3. turns the scores into advantages within the group ((score - mean) / std: only the differences between the pictures
   count, not the prompt's difficulty);
4. on `reward_train_steps` (4) of the denoising moves, one picture at a time, raises the log-probability of the moves
   behind the better pictures and lowers it for the worse (policy gradient), plus `reward_kl` (0.04) times the KL
   divergence to the LoRA as the stage started; AdamW at `reward_lr` (2e-5), gradients clipped at 1.

</details>

<details><summary>Files, probes, cost measured, running it alone and prompts</summary>

- **Starts from** the LoRA the steps saved (their weight average). `<job>.safetensors` stays the first stage's; the
  stage saves `<job>_reward_<step>` every `save_every` reward steps (pruned with `keep_checkpoints`) and
  `<job>_reward.safetensors`; its pictures are in `<job>/reward/`.
  - Probes continue every `probe_every` reward steps: a probe that beats the best of both stages saves
    `<job>_reward_best.safetensors`, and early stop ends the stage. When the stage's last step was not probed
    (`probe_every` not dividing `reward_steps`, or larger than it), a closing probe scores the final LoRA, so the
    stage always ends with its likeness on the run's scale.
- **Its own probe cadence and change readout (`reward_probe_every`, since 4.6.0):** 0 (default) leaves the stage on
  `probe_every` as above. N > 0 probes after every N reward steps (1 = each step), even when `probe_every` is 0 (it
  needs `face_refs` and/or `body_refs`), and those probes only watch: they never end the stage (the best checkpoint is
  still kept, and the closing probe still runs when the last step was not probed).
  - The stage takes a baseline as it starts: the last probe is reused when it scored these very weights (taken at the
    step the stage starts from, such as the first stage's closing probe or the step-0 probe of a `steps: 0` run),
    otherwise one probe runs after the weight average went into the LoRA.
  - After every probe the log gives one line, for example `Reward probe step 120: likeness +2.3 points since the stage
    began (face +3.1, body -0.4), pictures changed 4.2%`: the likeness change in points on the probes' scale, and the
    mean absolute pixel difference between each probe picture and the baseline picture of the same prompt and seed, as
    a percentage of the 0-255 range (pairs of different size are skipped).
  - The Monitor's likeness section shows the last values as two readouts, and `status.json` keeps them as
    `reward_change` (`[[step, points, picture %, face points, body points], ...]`).
- **Measured cost:** Krea 2 (nvfp4, 16 GB RTX 4060 Ti), 4 pictures of 512 px at 4 denoising steps with guidance 5.5, 2
  trained moves per update: about 77 s per reward step (with a turbo LoRA at guidance 1 the guidance passes go).
- **Alone:** `steps: 0` with a LoRA in `resume_from` runs only this stage, for example on a race winner's file (it
  does not follow a race in the same run).
- **Prompts:** `reward_prompts`, or by default eight varied close-up, upper-body and full-body prompts with the
  trigger word (full-body prompts dropped when the body weighs nothing, close-ups when the face does). Full-body
  prompts render 2:3 like the body probe; LoRA Isolation's fused trigger applies.

</details>

- **Risk:** the scorers are not differentiable here, so the LoRA cannot chase their gradients pixel by pixel, but it
  can still learn what they like more than a person does (reward hacking). The KL penalty, the small learning rate,
  the probes on their own fixed seeds and the [gold face scorer](#gold-face-scorer-face_gold) (AdaFace, on by default
  here: it picks the best checkpoint and warns when ArcFace runs ahead of it) are the guards; look at the pictures.
- **Cost:** every step renders the group (`reward_group` x steps forward passes, x2 with guidance) and trains
  `reward_train_steps` x `reward_group` x 2 forward passes (the policy and its reference). Every block recomputes
  during the stage (kept activations are released). One GPU (data parallel: the first), no fine-tune.

## Previous runs (run history)

The **Previous Runs** tab keeps the likeness history of every run, like TensorBoard, so runs can be compared after the
job folder has been reused (**Change save folder** above the table keeps this history in another folder, and offers to
move what is saved now).

A run with likeness scores writes one small file in `output/_history/` while it trains (a crash keeps what was saved)
and again when it ends. It keeps what the Monitor's two likeness charts plot, on the run's normalized scale: the
**mean face and mean body** score of the sample images at each sampling step (Identity similarity), and the smoothed
**face, body and combined** score at each probe (Likeness probes & controller).

Runs from before the history existed are imported from their job folders when the tab first loads, or with *Import old
runs*.

The tab and button names here are the classic UI's (at `/classic`). In the new UI the same run list is on the
**Runs** page, and charts side by side, Blind compare, Your votes, experiments and Score sample folders are on the
**Compare** page.

<details><summary>vast.ai runs in the list</summary>

**vast.ai runs** (since 3.46.0).

- The runs on the vast.ai instances the [Fleet tab](#several-instances-at-once-the-fleet) watches are listed too, with
  **Where** *vast.ai · RTX 5090* (local runs: *This PC*). Their charts come from the `status.json` the Fleet
  downloaded, or, without a download, from the scores the Fleet recorded while it watched; their probe images and the
  *Saved files* downloads appear once that run's probes or files are downloaded.
- A run still training is brought up to date whenever the Fleet records it. *Remove from history* hides a vast.ai run
  from this list only (it is not brought back); the Fleet's record and the downloaded files stay. Runs the Fleet never
  watched, or from before it existed, are not listed.

</details>

<details><summary>Overlay, rename, remove and export runs</summary>

Tick any number of runs in the table (name, start, state, steps, adapter, learning rate, last and best scores) to
overlay them: one colour per run, solid lines for the face, dashed for the body and thick for the combined score.

- The legend has one entry per run (click it to hide all of that run's lines) and the tooltip names each line
  (`<run> · face`). Above each chart is a *Show lines (all runs)* bar of Face / Body / Combined chips: switch one off
  to hide that line of every ticked run at once, and on again to bring it back.
- A race run draws each configuration's probe lines in its own colour, named after it (`<run> lora16`; the winner's
  after the race: `winner`); *Import old runs* adds that split to race runs saved before it existed, while their job
  folder is still there.
- *Rename* gives a run a name of your own and *Remove from history* deletes its history file only (never the job
  folder). *Export spreadsheet* downloads each ticked run's likeness spreadsheet (see *Export spreadsheet* under the
  likeness probes), from the raw probe scores the history keeps for it.

</details>

<details><summary>Run again, Queue again and Compare settings</summary>

**Run again and settings diff.** Each new run's history file keeps all of the run's settings (runs saved before 4.13.0
get theirs from *Import old runs* while their job folder still holds that run, and vast.ai runs from the `config.yaml`
the Fleet downloaded; a run whose settings were never kept has only a part of them).

- Tick runs and use the buttons under the table. **Open in Train tab** (one run) fills the Train tab with that run's
  settings under a free job name and takes you there; the notice has an Undo, and says how many settings an old run
  did not record (they stay at their defaults, so check the model and dataset paths).
- **Queue again** (one or more runs) adds each run to the queue again; leave **Seeds** empty to keep each run's seed,
  type `+1` to add one to it, or give a list such as `1-4` or `1, 3, 7` to queue every ticked run once per seed, named
  `<job>_s<seed>`.
- Choose **This PC** or, when a Fleet is set up, **Fleet** (the first idle instance takes each run; when a run would
  upload files of this computer, files it sent for that run before, it lists them with their sizes first and queues
  that run only on **Upload and queue**).
- A run whose settings were only partly recorded is not queued, and the notice says why.
  - A vast.ai run's settings were written by the instance, so a job name in them that is a path is refused, and so is a
    network path (a shared folder of another computer) in any of its settings when it is queued again on This PC or
    opened in the Train tab (which leaves a network output folder or resume state out); a run of this computer's own is
    taken as it is.
- **Compare settings** (two to four runs) lists only the settings that differ, one column per run; settings a run did
  not record are not compared.

</details>

<details><summary>Experiments: the same settings on several seeds</summary>

**Experiments** (since 4.16.0). An experiment repeats each configuration with several training seeds, because runs of
the same settings differ by several points and one run cannot tell a better setting from luck.

- To make one, tick runs and use **Queue again** with **Seeds** such as `1-4` and an **Experiment name**: every ticked
  run becomes one arm (its own arm name if it has one, else its label cut to 40 characters) with one run per seed. Or
  set *Experiment* and *Arm* under Advanced > Experiment on the Train tab (the same arm, a different seed for each
  run). Both only tag the runs; training is unchanged.
- The **Experiments** section, above Saved files, lists the experiments newest first. Pick the metric (combined, face,
  body or gold), which probes count (the second half of each run, or from a step), how they become one score per run
  (mean, best or final) and the baseline arm; your choices are kept per experiment.
- The table gives each arm's runs, mean, spread (sd) and 95% interval, the copy-limit breaches, how much of the
  framing was kept, where the score came from and its runs. Under it, each arm gets a verdict against the baseline:
  whether the gap is settled or inside the noise, and how many runs per arm would settle it.
- The run, not the probe seed, is the unit: the probes of one run share its LoRA, so more probes do not make the arm
  more certain, more runs do. **Runs with the same settings in your history** pools every saved run that has the
  baseline's exact settings, tagged or not, so a single new run can be read against the spread you have already seen.
  The chart shows every run as a dot, each arm's mean as a diamond and its interval as a line.

</details>

<details><summary>Blind compare and Your votes</summary>

**Blind compare.** (since 4.17.0) The automatic scores are a guide, and your eye is the judge, so Previous Runs lets
you vote without knowing which picture is which. Tick one or two runs and press **Blind compare**: with two runs you
pick a step for each (default: the run's best step, snapped to a step that kept probe images); with one run you pick
two of its steps.

- The dialog then shows the kept probe images of the same kind (face, body or a check) and probe seed side by side as
  X and Y, in a coin-flipped order per pair, with no run or step on screen and the pictures served through opaque
  tokens (`/rz-blind/<token>`, expiring after two hours) instead of file paths.
- Vote **X is better**, **Y is better** or **Same** (or press 1, 2, 3; the new UI also has **Both bad**, which counts
  as a loss for both sides); "X was <run> step N" shows for a moment, then the next pair comes.
- **Skip** leaves a pair unvoted and **Stop** ends the round. The **Show names** switch turns blinding off: the votes
  are still saved, but with `blind: false`, and the tally ignores them. Each vote keeps both pictures' face, body and
  combined scores at that moment.
- **Your votes** (after Experiments) tallies wins, losses, ties and win share per run and step, for the ticked runs
  (all of them when none is ticked): only blind votes count, only your latest vote on each comparison (the two items,
  the probe and the seed), and a tie counts for both sides.
- Under it, the agreement table gives for each automatic score (face, body, gold, combined) on how many of your
  decided votes it scored both pictures, and how often the higher score was the one you picked, for example "Combined
  agreed with you on 14 of 20 votes (70%)".
- Votes where you said Same, or the score tied or was missing, are left out of that table. Votes are stored in
  `_votes.json` in the history folder (it is not a run, so the run list skips it); **Forget all votes** deletes them
  after a confirmation. A race's comparison uses the winner's images, not each configuration's.

</details>

<details><summary>Region sweeps and training maps</summary>

**Region sweeps and training maps.** Under the likeness chart, *Region sweeps* overlays the ticked runs' region sweeps
(the Monitor's chart): pick a region (subject, face, hair, skin, clothes, background) and turn the training or
held-out pictures on or off; the line is the share of the region's starting error that is gone at each step, one
colour per run, held-out pictures dashed.

- *Training maps* shows the same training picture of every ticked run side by side (Picture 1, 2, 3 is each run's own
  first, second and third map picture), at the step you pick (a run with no capture there shows its latest one before
  it). Choose the map, the noise level and, for *Learned since the start*, how it is measured: the default, *Share,
  same scale for every run*, puts every picture on one colour scale, so two runs' colours mean the same.
- The history keeps both after the job folder is reused: the sweeps in the run's history file, the maps as a copy of
  its `training_maps/` folder in `output/_history/<run>/maps/` (copied when the run ends; a run that is still training
  is read from its job folder).
- A vast.ai run has them once its `region_sweep.jsonl` / `status.json` and `training_maps/` folder are downloaded. A
  run saved before this existed gets them from *Import old runs* while its job folder still holds that run. Runs
  without sweeps or maps (turn on Training maps before a run) say so.

</details>

<details><summary>Saved files and chart chips</summary>

**Saved files** (under the table) has the Monitor's downloads for a ticked run (with several ticked, pick which): one
LoRA, all of them as a zip, the logs and settings as a zip, or all the probe images or all the sample images as a zip,
so a run's files can still be fetched after the next run starts.

They come from the run's job folder while it still holds that run: a later run of the same job name reuses the folder,
and then the section says so (runs since v2.29.0 record their id in `status.json`; for older runs any later saved run
of the same job name counts).

During a race the Monitor's *Likeness probes & controller* chart has the same chips, *Show lines (all
configurations)*: switch Face, Body or Combined off to hide that line of every configuration at once.

</details>

<details><summary>Compare on one scale</summary>

**Compare on one scale** (above the *Likeness probes & controller* chart) rescores the ticked runs and the table on
the same face span / curve, body span / curve and face weight, instead of each run's own settings: runs trained with
different scale settings, or before a default changed, then compare fairly.

Each run keeps its own floor (its step-0 probe) and its references' own level; the smoothing is its own too.
*Recommended* sets face 1.1 / 3, body 1 / 1 and 80% face. Runs saved before v2.9.0 stay on their own scale unless
their raw probe scores were added (*Import old runs*, while the job folder still holds the run); a note names them.
The probe images' captions keep each run's own scores. A run that is still training updates live.

</details>

<details><summary>Probe images side by side</summary>

**Probe images** (below the charts) puts the ticked runs' likeness probes side by side: pick Face or Body and a probe
step (the arrows step through them).

- The images are grouped by test picture (*Face probe 1*, *Face probe 2*...), with every ticked run, or each
  configuration of a race, side by side under it as square thumbnails with their face / body / combined scores. A run
  probed on another interval shows its latest probe before that step, marked.
- Click an image to see it full size (its arrows, or the arrow keys, step through the shown images); tick the box in
  the corner of any two (any run, any step) to open them side by side, large, with their scores (*Compare* opens them
  again, *Clear* starts over). When the ticked runs used different probe settings (prompts, seed, size, steps,
  guidance, turbo LoRA or resolutions) a note says which: their probes are not the same test then.
- The images are kept with the run, as small JPEG copies in `output/_history/<run id>/`, so a later run with the same
  job name does not replace them; *Remove from history* deletes them too. Runs saved before v2.4.0 get theirs from
  *Import old runs* while their job folder still holds that same run.

</details>

On a phone the table shows the run, steps, adapter and the combined and best scores (the rest is on a wider screen),
the probe images sit two across, the charts grow taller for a long legend, and *Compare* puts the two images one above
the other.

## Configuration race (`race`)

Not sure which settings suit a dataset? `race: true` trains several configurations in one run and lets the likeness
probes pick. Each configuration trains until its next probe (`probe_every` steps), then the next one does; once all of
them have been probed (a round), the one with the lowest smoothed combined probe score is dropped.

`race_warmup_probes` rounds pass before the first drop. The last one keeps training until `steps`, counted in its own
steps, so the race costs extra steps: with N configurations, W warm-up rounds and a probe every P steps, P x (W x N +
N(N+1)/2 - 1) steps of racing before the winner continues alone (10 configurations, 2 warm-up rounds, a probe every
100 steps and 3000 steps: about 9300 steps in all, 3.1x one run; the WebUI shows the total).

<details><summary>A smallest gap to drop (race_drop_margin)</summary>

**A smallest gap to drop (`race_drop_margin`, default 7.5).** The round's lowest leaves only when its smoothed
combined score is at least this many points below the round leader's; 0 drops the lowest however small the gap.

- The reason is training noise: in a test race of two identical rows (same initialisation, image order and noise; 8
  probe seeds, run on two seeds), the rows' smoothed scores were up to 7.0 points apart in the middle of the run and
  1.3 to 2.1 points apart at the end, with nothing different between them.
- Two identical rows on one recipe is a small sample, and with more rows the gap between the best and the worst of
  equal rows is larger, so 7.5 is a floor, not a guarantee.
- A round whose gap is too small drops nobody; after `race_max_close_rounds` (3) such rounds in a row, or once the
  lowest has trained `steps` of its own, it leaves anyway so the race still ends. A round in which someone else leaves
  (drift, patience, by hand) starts the row of close calls again.
- The log says which (`b is out (lowest, 9.1 points below a)` or
  `too close to call: b is 4.2 points below a, needs a gap of 7.5 points`), and the race report carries a `noise_note`
  with the same warning. Saved configs without the setting get 7.5. A close call costs a round of every remaining
  configuration's steps, which the step estimate does not count.
- The margin does not tell equal rows apart: replayed on that test race, one of the two identical rows still leaves
  after 3 close calls (in the fourth round after the warm-up: round 4 without one, round 6 after 2 warm-up rounds),
  logged as too close to call rather than as worse. Raise `race_max_close_rounds` to keep close rows longer, at the
  cost of their steps.

</details>

<details><summary>Drop only when the seeds agree (race_drop_confidence)</summary>

**Also drop only when the seeds agree (`race_drop_confidence`).** An extra check on top of the margin. Every
configuration is probed on the same seeds, so each seed compares two of them like for like.

- With `race_drop_confidence: 0.9` the lowest also needs a one-sided paired t-test on its per-seed scores (the
  combined, normalized, unsmoothed ones) to put it below the round's leader with 90% confidence, pooling the rounds
  since the last drop (after the warm-up, at most the last 4). It checks that the probe seeds agree on the gap; the
  seeds move together with training noise, so they cannot see it, and the margin covers that.
- A round that fails either check is too close to call, with the same `race_max_close_rounds` limit. With 1 probe seed
  the test needs 3 rounds of evidence; 2 or more `probe_seeds` decide sooner. 0 (the default) turns the test off.

</details>

<details><summary>Drop a configuration that leaves the prompt (race_drop_drift, experimental)</summary>

**A configuration that leaves the prompt (`race_drop_drift`, experimental).** With the [prompt
check](#probe-prompt-presets-and-the-prompt-check) reading the probes, `race_drop_drift: 0.5` drops a configuration
whose renders have left their prompt's frame in at least half of the prompt that drifted most, for
`race_drop_drift_probes` (2) of its own probes in a row, after the warm-up.

The last one never leaves, and when every one left is over the threshold the least drifted stays. A round that drops
for drift drops nobody for the score as well, and a configuration dropped this way cannot win on an earlier best
score. It works with `race_drop_lowest` on or off; for seed rows turn it off. Unit-tested only.

</details>

<details><summary>Slow starters (race_patience_drop, race_drop_lowest)</summary>

**Slow starters (`race_patience_drop`, `race_drop_lowest`).** Dropping the lowest each round cuts a setting that
learns slowly but would end higher. With `race_patience_drop: true` a configuration leaves as soon as its own probes
have not improved (by more than `likeness_noise_band`) for `race_patience` (3) probes in a row, whatever the others
score, and the rest race on.

- `race_drop_lowest: false` stops the round drops altogether: every configuration trains all the steps (`steps` must
  be a multiple of `probe_every`) unless the patience drop ends it, at up to one full run per configuration. Either
  way the winner is decided at the end: the configuration whose best smoothed score was the highest at any point.
- Its best checkpoint becomes `<job>_best.safetensors` and its settings `<job>_winner.yaml`; the last one racing
  trains on to the end with the run's own file names (`<job>.safetensors`), and the log says when that is not the
  winner; its best checkpoints stay in its own `<job>_<name>_best.safetensors` until then, so the winner's copy never
  replaces one of them.
- A configuration that leaves on patience is saved as `<job>_<name>_dropped.safetensors`, one that finished its steps
  as `<job>_<name>_final.safetensors`, and each keeps its `<job>_<name>_best.safetensors`. Both work with the round
  drops on (`race_drop_lowest: true`), and in parallel races.
- `race_patience_rising: true` gives one a chance to come back after a dip: out of patience, it stays as long as each
  probe's smoothed likeness is higher than its previous probe's, and leaves at the first probe that is not (beating
  its best resets the count as usual). The log and Monitor show who stayed.

</details>

<details><summary>Relay: everyone continues from the round's winner (race_follow)</summary>

**Relay: everyone continues from the round's winner (`race_follow: true`).** Nobody is dropped. After each round
(every configuration trained `probe_every` steps and was probed) the round's winner, the highest smoothed combined
score, hands everything it learned to the others: its LoRA weights, optimizer state, weight average and likeness
history (best, smoothing, patience).

- Each keeps its own settings, seed, image order, noise, learning-rate schedule and likeness lr factor, and trains the
  next round from there. Rows that differ only in their seed make this the best of several random paths at every
  probe, instead of whole runs on different seeds: the WebUI's **Add seed racers** button (seeds `1-4`, or `1, 5, 9`)
  adds one `seed=` row per seed and turns the relay on.
- Every configuration trains all the steps (`steps` must be a multiple of `probe_every`): N configurations cost N
  runs' steps. The last round's winner is the run's LoRA (`<job>.safetensors`, its settings `<job>_winner.yaml`), the
  others are saved as `<job>_<name>_final.safetensors`, and since they share one lineage, the best checkpoint any of
  them reached is `<job>_best.safetensors`.
- Rows must share the LoRA's shape (no `lora_rank`, `lora_alpha`, targets, blocks, text embedder, network type, LoKr
  factor, OFT or DoRA rows; `lora_dropout` and `module_dropout` are fine), the drop and patience rules are ignored,
  `race_drop_drift` must be 0, and it does not run with `race_parallel`.
- A configuration on another kind of optimizer than the winner's starts its optimizer state over (the log says so;
  Automagic 3 and 5 count as different kinds). With 4 seeds the round's best of 4 probes is somewhat lucky: the probe
  noise (a few points) is part of what picks the winner, so more probe seeds (`probe_seeds`) make the choice steadier.

</details>

<details><summary>Pick the relay's leader yourself (race_pick; the GPUs sit idle while it waits)</summary>

**Pick the relay's leader yourself (`race_pick: true`, since v3.12.0).** In a relay, each round ends with the run
waiting instead of following the highest score: look at the round's probe images (Monitor > Images; each racer's carry
its name), then press **Continue from** on a racer in the Monitor's race table, and everyone continues from that one's
LoRA as above.

- In the last round your pick is the run's LoRA (`<job>.safetensors`, `<job>_winner.yaml`). The run waits
  `race_pick_minutes` at most (default 30, `0` = until you pick); with no pick by then, or a Stop while it waits, the
  highest smoothed score leads as without picking.
- The log and `race.json` record each round's pick (`picked`: `you`, `waited` or `stopped`) and the highest scorer
  (`suggested`). The GPUs sit idle while the run waits, and a rental bills for that time. The pick reaches the trainer
  as a `RACE_PICK` file in the job folder (the racer's name), so a script can pick too. Not used outside a relay.

</details>

<details><summary>One configuration per GPU (race_parallel)</summary>

**One configuration per GPU (`race_parallel: true`).** With `multi_gpu: data_parallel` on two or more GPUs, the
configurations of a round train side by side instead of in turn: each GPU's model copy trains its own configuration at
the same moment, both run the same `probe_every` steps, and each is probed at the end of its turn as before.

- With an odd number left, the last one of the round trains alone over every GPU when its step has batches enough
  (`gradient_accumulation` 2 or more, the batches split by the GPUs' measured speeds) and that is faster than the
  first GPU alone (by 5%), else on the first GPU only. The winner trains on the same way.
- Every configuration sees `batch_size` x `gradient_accumulation` images per step, wherever it runs, so the comparison
  stays fair (plain data parallel gives each step that many images on every GPU). Each configuration owns its
  parameters, optimizer and weight average, parked on the CPU while it waits; the model copies carry the weights of
  whoever trains there. Not with the identity loss or self-training; `torch.compile` is off; no training states.
- Manual drops, the gallery and the race table work as before (the table marks every configuration that is training).
  A three-configuration test on an RTX 5060 Ti and an RTX 4060 Ti ran two at once at about 6.6 s per step each,
  against about 13 s one after the other.
- **Before 5.29.0 the configurations could lose their weights to each other.** When one was loaded for a probe, for
  samples or for a region sweep, its weights were copied over those that the configurations on the other GPUs were
  training. It took LoRA parts of the same shape: the same kind and rank, as in a race over learning rates or seeds
  (with DoRA the magnitudes at any rank). The first GPU's configuration kept its own.
  - With two GPUs the second one's went on from its own weight average instead of its weights. With more GPUs all but
    the first's went on from the last GPU's average, after every round.
  - With `lora_ema: 0` they went on from another configuration's LoRA, and were probed, sampled and saved with it too.
  - Run such a race again before you trust its winner. The fix was tested on a CPU with stand-in GPUs, not on real ones.

</details>

<details><summary>Region sweeps, the Monitor, and dropping one by hand</summary>

**Region sweeps and held-out photos in a race.** They work in both race modes as a report: every configuration is
swept on its own steps against its own first sweep, the same photos are held out of all of them, and nothing is
stopped or saved from them; region watch and region steering stay off in a race. The details are under [Region sweeps
and held-out photos](#region-sweeps-and-held-out-photos-experimental).

**On the Monitor.** The *Likeness probes* chart draws every configuration's smoothed face, body and combined scores as
its own lines, named after it (`lora16 face`, `lokr8 combined`): one colour per configuration, the combined score
thick, the body dashed; after the race the winner's go on as `winner`.

**Dropping one by hand.** The Monitor's race table has a *Drop* button on every configuration still in the race (after
a confirmation). The trainer reads the request after the current step: the configuration stops, its LoRA is saved as
`<job>_<name>_dropped.safetensors`, and the race goes on without it.

- If it was the one training, the next one takes over at once; a round it was the last of to be probed ends with this
  drop instead of dropping the lowest score as well; with one left, that one wins and trains on to `steps` like any
  winner.
- In a race decided at the end (`race_patience_drop`, or `race_drop_lowest: false`), a configuration dropped by hand
  cannot win on an earlier best score (before 3.18.0 it could). Without the WebUI, put the configuration's name in a
  file `RACE_DROP` in the job folder (one name per line); the trainer reads and removes it.

</details>

<details><summary>Example, and what a configuration may change</summary>

```yaml
race: true
race_warmup_probes: 1
race_configs:
  - name: base                     # the run's own settings
  - name: lr2e-4
    learning_rate: 2.0e-4
  - name: rank32_tf
    lora_rank: 32
    lora_alpha: 32
    lora_targets: [q, k, v, o, ffn_up_gate, ffn_down, text_fusion]
  - name: identity_ts
    timestep_sampling: identity
    lora_ema: 0
```

A configuration may change:

- the learning rate and optimizer settings;
- the timestep sampling and loss settings (including region weights, the identity loss and the curriculum);
- the adapter type and its settings, the LoRA rank, alpha, targets, blocks, dropout and module dropout, and the LoRA
  start (EVA);
- caption dropout, flips, crop augmentation and look warm-up;
- self-training and the copy check, the seed and the quantized backward;
- LoRA Isolation's DOP weight and interval when the run has isolation on.

The full list is `race.RACE_KEYS`, also under *What a configuration may change* in the WebUI. PSOFT, DeLoRA and the
`prodigyplus` optimizer cannot race.

The model, quantization, GPUs, dataset, resolutions, probes, batch size and the training adapter are shared: they are
set up once for every configuration (images, batches, model copies), so they cannot differ per row.

- The comparison is kept fair: every configuration starts from the same LoRA initialisation for its shape, sees the
  same images in the same order with the same noise, and is probed at the same own step with the same seeds.
- The trainer keeps one set of LoRA wrappers over every configuration's layers; switching parks the outgoing
  configuration's weights, optimizer state and weight average on the CPU, so only the training one takes GPU memory.
- Configurations that differ in region weights get their own region maps in the cache.

</details>

<details><summary>Files a race writes</summary>

While the race runs, a configuration's files carry its name (`<job>_<name>_<step>.safetensors`,
`<job>_<name>_best.safetensors`, and samples and probe images prefixed with it).

A dropped configuration is saved as `<job>_<name>_dropped.safetensors` (its weight average). The winner continues
under the run's own file names, its best file is copied to `<job>_best.safetensors`, and `<job>_winner.yaml` holds its
full settings (resume or retrain from it). `race.json` and the Monitor tab show every configuration's score per round.
Training states are saved only after the race, and a race cannot resume or step up resolutions.

</details>

## LoKr (`network_type: lokr`)

Instead of a rank-r LoRA pair, each layer learns a Kronecker pair: `w1` [a, b] with a, b the largest divisors of the
layer's output / input size that are at most `lokr_factor`, and `w2` [out / a, in / b] full-matrix; the update is
kron(w1, w2), applied without materializing it. w1 starts kaiming-uniform and w2 at zero, so the delta is zero at step
0 and both factors get gradients from step 1 (the LyCORIS / Fizgig conventions).

Factor 8 is Fizgig's measured default ("the highest likeness we've ever measured, with noticeably more natural skin
than standard LoRA on the same data"; ~20% slower steps; files ~1/64 of the weights, about 400 MB on a 12B model; no
quality gain above 8).

<details><summary>Settings, file format and where it loads</summary>

- `lora_rank`, `lora_alpha`, `lora_plus_ratio` and `lora_dropout` are LoRA-only; a LoKr layer's scale is 1.
  - `lora_dropout` acts on LoRA, OFT + LoRA, LoRA + LoKr, OFT + LoRA + LoKr, DeLoRA and PSOFT. With LoKr, LoHa, GLoRA,
    OFT, BOFT and OFT + LoKr it does nothing, and the run says so. HRA refuses it.
- Saved keys are LyCORIS: `<stem>.lokr_w1`, `.lokr_w2`, `.alpha` (1.0), with the family's usual stems
  (`transformer.<module>` for the families saved in the diffusers / PEFT layout, FIBO 2.0, Krea 2 and Qwen-Image 2.1;
  `diffusion_model.<module>` for the others).
  - ComfyUI's LoRA loader takes both for MOSS-Image and Krea 2 (it maps the diffusers stems); diffusers has no LoKr
    loader and ComfyUI has no map for FIBO 2.0's diffusers names, so a FIBO 2.0 LoKr loads only back into RulZ AI
    Trainer. The metadata carries `ss_network_module: lycoris.kohya` and
    `ss_network_args: {"algo": "lokr", "factor": N}`.
- A LoKr file (Fizgig's, ai-toolkit's, LyCORIS) also works as a sampling-only `turbo_lora` / `sample_lora`;
  low-rank-stored factors (`lokr_w2_a/b`) are rebuilt, Tucker (`lokr_t2`) is not.
- EMA, the configuration race (one row `network_type=lokr, lokr_factor=8` against a LoRA row trains both on the same
  layers and lets the probes pick), the sampling model and data parallel all handle it.

</details>

## OFT (`network_type: oft`), BOFT (`network_type: boft`) and DoRA (`dora`)

Two more adapters to race against LoRA and LoKr. Both save files ComfyUI's LoRA loader applies as they were trained:
its own weight-adapter code, run on the saved keys, reproduces the training forward to about 1e-7 (plain and int8
weights, with and without the OFT constraint). diffusers has no loader for either.

| `network_type` or switch | What it does | State here |
| --- | --- | --- |
| `oft` | rotates each layer's output channels in blocks | the one confirmed gain on Krea 2 |
| `boft` | OFT in several stages | not yet tested on real weights |
| `dora: true` | splits a LoRA's or LoKr's change into direction and magnitude | tied a plain LoRA on Krea 2, one seed ([test results](docs/experimental-test-results.md)) |

<details><summary>OFT in detail</summary>

- **OFT** (orthogonal fine-tuning, LyCORIS diag-OFT). Instead of adding to a layer it rotates the layer's output
  channels in blocks of `oft_block_size` (32; the largest divisor of each layer's outputs up to it), with an
  orthogonal R from the Cayley transform of a skew-symmetric matrix, so the base model's structure (its weights' norms
  and angles) is kept.
  - The OFT paper reported better subject identity than LoRA (DINO 0.632 vs 0.613 on DreamBooth objects with Stable
    Diffusion) and stable results over long runs where LoRA drifted.
  - `oft_constraint` > 0 (COFT) caps how far each layer rotates. Blocks start at zero (R = I). The rotation is applied
    to the frozen layer's output, so it trains on int8 / nvfp4 weights as they are.
  - Keys: `<stem>.oft_blocks` [blocks, size, size] and, with a constraint, `<stem>.alpha` (ComfyUI reads it as that
    cap). Rank, alpha, LoRA+ and DoRA do not apply.
  - Measured here: the one confirmed gain on Krea 2 at lr 1e-4, but on Qwen-Image 2.1 at the same lr it overtrained
    with adamw8bit and with Muon (fast early gains, then face likeness below the untrained model's, training-photo
    backgrounds in the probes, copy over 0.6 by step 200).
  - At 5e-5 it held the face and was the only run that kept the full-body framing, second to Keel on likeness: on
    Qwen-Image 2.1 use about half Krea 2's lr ([test
    results](docs/experimental-test-results.md#qwen-image-21-optimizers-and-oft)).

</details>

<details><summary>BOFT in detail</summary>

- **BOFT** (butterfly orthogonal fine-tuning; `network_type: boft`; since 4.62.0; **not yet tested on real weights**).
  - OFT in several stages: instead of one block-diagonal rotation, `boft_stages` (2) rotations are applied one after
    the other, each after a shuffle of the channels, so stage k mixes channels across twice the span of stage k - 1
    and the stages together can move channels that one OFT's blocks never touch, with far fewer weights than one big
    block.
  - Source: Liu et al., "Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization" (ICLR 2024); the files
    follow LyCORIS' butterfly OFT (the same as HF PEFT's BOFT in method). It is OFT's closest relative, and OFT is the
    one confirmed gain on Krea 2 ([test results](docs/experimental-test-results.md)), which is why it is worth a race
    row; nobody has measured it here.
  - Settings: `oft_block_size` (32, the largest even divisor of a layer's outputs up to it that leaves the block count
    divisible by 2^(stages - 1); a layer that cannot have all the stages gets fewer, and one log line says how many
    and which sizes), `oft_constraint` (the cap on the whole rotation), `oft_scaled_lr` (blocks grouped by size, as
    for OFT) and `boft_stages`.
  - Each stage costs about one OFT's weights, step time and activation memory, so the cost grows with the stages. A
    layer with an odd number of outputs cannot be a BOFT layer: leave it out of `lora_targets`.
  - Keys: `<stem>.oft_blocks` [stages, blocks, size, size] (4-D) and always `<stem>.alpha` (the cap, 0.0 for none:
    ComfyUI's BOFT adapter reads a missing alpha as an error and leaves the layer unpatched). They load in ComfyUI's
    normal LoRA loader, which merges them into the weight exactly as trained (the tests reproduce its `boft.py`
    merge); not in diffusers.
  - ComfyUI's bypass loader also rotates the bias, which the merge and the training forward do not: a bypass-loaded
    BOFT file differs there. Rank, alpha, LoRA+, DoRA, Hull, weight noise, soups and post-hoc EMA do not apply, as for
    OFT; an OFT file does not load into a BOFT run or the reverse.

</details>

<details><summary>DoRA in detail</summary>

- **DoRA** (weight-decomposed LoRA, on a LoRA or a LoKr). The merged weight is W' = (W + delta) * m / ||W + delta||
  per input column: the adapter steers the direction, and a magnitude m per input channel trains on its own (it starts
  at ||W||, so the layer is unchanged at step 0).
  - The norm is computed every forward from the dequantized weight, without gradient (the DoRA paper's memory saving),
    so steps cost more. Saved as `<stem>.dora_scale` [1, in] next to the LoRA / LoKr keys.
  - The input axis is deliberate: ComfyUI's `weight_decompose` normalizes the merged weight on that axis, but on the
    output axis it divides by the original weight's norm, which would not match what DoRA trains. A plain LoRA resumed
    with `dora: true` starts its magnitude where the loaded weights leave it.

</details>

<details><summary>Scaled OFT learning rate (oft_scaled_lr, untested)</summary>

- **Scaled OFT lr (`oft_scaled_lr`, experimental, untested).** OFT trains a skew-symmetric Q = B - B^T per block, so
  an Adam-type step moves each of a block's b - 1 off-diagonal pairs by about 2 x lr and each output channel's
  rotation by about 2 x lr x sqrt(b - 1) (Muon's step grows the same way): at one learning rate a block of 64 moves
  about twice as far as a block of 16, so a race of block sizes also races step sizes.
  - `oft_scaled_lr: true` gives each block size its own learning rate, `learning_rate x sqrt(31 / (b - 1))`, so every
    size moves about as far as a block of 32 (the default: unchanged).
  - OneTrainer's Scaled OFT divides Q by 2 x sqrt(b - 1) in the forward for the same reason; as a learning-rate factor
    it is the same under Adam and the saved `oft_blocks` stay what ComfyUI reads. Layers whose outputs do not divide
    by `oft_block_size` get smaller blocks and so a higher rate. Ignored by the self-tuning optimizers and Hull. A
    race key.

</details>

- PSOFT is refused in a race (run it as separate jobs).
- In a race: rows like `network_type=oft, oft_block_size=32` or `dora=true` next to a LoKr row train on the same
  layers from the same start, and the probes pick. EMA, the sampling model, data parallel, `resume_from` and the
  race's saved files all handle both.

<details><summary>Measured cost</summary>

- Measured cost, Krea 2 nvfp4 at 0.25 MP on the 16 GB RTX 4060 Ti (12-step runs, steady step time; for likeness see
  the [test results](docs/experimental-test-results.md)):

  | Adapter | Trainable weights | Step | Blocks kept from the recompute |
  |---|---|---|---|
  | LoKr 8 | 195 M | 3.5 s | 2 |
  | OFT block 32 | 58 M | 2.6 s | 4 |
  | LoKr 8 + DoRA | 197 M | 4.9 s | 1 |

  DoRA's extra time is the norm from the full (dequantized) weight in every forward and its recompute; while samples
  and probes render it is computed once per layer per round (a probe: 14-15 s, as LoKr's). ComfyUI's own loader (a
  2026-10-20 build) read every key of the three race files above and merged them without errors.

</details>

## OFT + LoRA (`network_type: oftlora`) and the other combined adapters

New in 4.65.0: an OFT rotation and a plain LoRA trained together on the same layers. **Never run on real weights here:
there are no likeness numbers yet.**

<details><summary>What it trains, settings, file, loading and refusals</summary>

- **What it trains.** For every targeted layer, the frozen layer's output y is rotated by OFT's blocks and a LoRA is
  added on top: `out = y + m * (R - I)^T (y - bias) + m * (alpha / rank) * up(down(x))` per block of output channels,
  where m is the strength. The rotation is plain OFT's (the bias is left out of it); the LoRA is not rotated and the
  fused LoRA path is not used.
- **Settings.** `network_type: oftlora` with OFT's `oft_block_size`, `oft_constraint` and `oft_scaled_lr`, and the
  LoRA's `lora_rank`, `lora_alpha` and `lora_plus_ratio` (LoRA+ lifts only the LoRA's up matrices).
  - New: `oftlora_oft_lr_ratio` (default 1): the rotation blocks learn at `learning_rate x ratio` (times OFT's scale
    for their block size when `oft_scaled_lr` is on). Automagic and Keel set their own rates and ignore it with a
    warning. `lr_alpha_scale` does nothing for this kind (one rate trains both halves). Weight noise acts on the LoRA
    half only. Races can put LoRA, OFT and OFT + LoRA rows side by side.
- **The saved file is one safetensors file with two halves.** Every key starts with `rz_oft.` (the keys a plain OFT
  file would hold) or `rz_lora.` (the keys a plain LoRA file would hold, in the run's `lora_format`); there are no
  other keys. The metadata has `rulztrainer_network` = `oftlora` and `rulztrainer_oftlora_layout` = `1`. The kohya
  format is refused.
- **Where it loads.** Only through the **RulZ OFT + LoRA + LoKr Loader** node (called RulZ OFT + LoRA Loader in
  ComfyUI-RulZnodes 1.17.0, which reads OFT + LoRA files) from ComfyUI-RulZnodes **1.17.0 or later**, which has
  separate OFT and LoRA strengths; put it first after the model loader.
  - Stock LoRA loaders load nothing from the file and log "lora key not loaded" warnings (ComfyUI keeps one alpha per
    layer and only the last adapter, which is why the halves carry prefixes). diffusers cannot load it.
  - Checked on CPU against ComfyUI's own `load_lora` and `calculate_weight`: the two halves, applied OFT first and
    then LoRA, give the trainer's merged weight to within 1e-6 (fp32) in the comfy, folded, comfy_ab and peft layouts,
    with and without the constraint, at strengths 1 and 0.5.
- **Resume, the LoRA tester and probes** read the file back exactly (a run resumes from its state folder's
  `lora.safetensors`). The tester finds the kind by the key prefixes.
- **Refused with OFT + LoRA** (the config or the tool says why): DoRA, kohya export, a full fine-tune, the `hull`
  optimizer, soups, post-hoc EMA and the intruder tool (the in-training weight average, `lora_ema`, works as it does
  for OFT and LoRA); also using the file as a sampling-only LoRA or training adapter, and loading a plain LoRA or OFT
  file into an OFT + LoRA run or the reverse.

</details>

- **Not tested on real weights.**

### OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr

Three more combined kinds, built on the same code as OFT + LoRA (one table of parts in `combined.py`). **Never run on
real weights: there are no likeness numbers yet.** Each trains its parts together on the same layers and saves ONE
file:

| `network_type` | parts | forward |
| --- | --- | --- |
| `oftlokr` | OFT + LoKr | `y + m (R - I)^T (y - bias) + m kron(w1, w2) x` |
| `loralokr` | LoRA + LoKr | `y + m (alpha / rank) up(down(x)) + m kron(w1, w2) x` |
| `oftloralokr` | OFT + LoRA + LoKr | all three parts |

<details><summary>What they train, settings, file, loading and refusals</summary>

- **What they train.** The OFT part rotates the frozen layer's output as above; the added parts (a LoRA, a LoKr) are
  not rotated. The LoKr part is a plain LoKr's (`lokr_factor`), always at scale 1: `alpha` and `lora_alpha` do not
  touch it (OFT + LoKr has no LoRA part, so `lora_rank` and `lora_alpha` do nothing for it).
- **Settings.** `network_type` with the parts' own settings: `oft_block_size`, `oft_constraint`, `oft_scaled_lr` and
  `oftlora_oft_lr_ratio` for an OFT part; `lora_rank`, `lora_alpha` and `lora_plus_ratio` for a LoRA part;
  `lokr_factor` for a LoKr part. New: `combined_lokr_lr_ratio` (default 1): the LoKr tensors learn at
  `learning_rate x ratio`, in an optimizer group of their own when the ratio is not 1.
  - Automagic, Keel and Hull set their own rates and ignore both ratios (with a warning each); prodigyplus refuses a
    ratio other than 1. DoRA, a full fine-tune and the `hull` optimizer are refused, as for OFT + LoRA; weight noise
    acts on the LoRA and LoKr tensors, never the rotation. The WebUI shows each setting for the kinds that use it.
- **The saved file** is one safetensors file, layout 2: every key starts with `rz2_oft.`, `rz2_lora.` or `rz2_lokr.`
  (the keys a plain file of that part would hold, in the run's `lora_format`; no other keys). The metadata has
  `rulztrainer_network` = the kind and `rulztrainer_oftlora_layout` = `2`.
  - OFT + LoRA files stay layout 1 with `rz_oft.` / `rz_lora.` exactly as 4.65.0 wrote them, and a reader of one
    layout refuses the other. Readers find the kind from the key prefixes, never from the metadata, and refuse an
    unknown prefix, keys of both layouts, a key without a prefix, a wrong set of parts or a metadata layout other than
    1 or 2. The kohya format is refused.
- **Where they load.** Only through the **RulZ OFT + LoRA + LoKr Loader** node, ComfyUI-RulZnodes **1.18.0 or later**
  for the LoKr kinds, with a strength per part (put it first after the model loader: the OFT part rotates whatever
  patches came before it). Stock loaders load nothing from the file; diffusers cannot load it.
  - Checked on CPU against ComfyUI's own `convert_lora`, `load_lora` and `calculate_weight` (each part's prefix
    removed, applied OFT, then LoRA, then LoKr, at strengths 1, 0.5 and 0.25): the result equals the merged weight
    `W' = W + m_oft (R - I)^T W + m_lora s up @ down + m_lokr kron(w1, w2)` to within 1e-6 in fp32 (comfy, folded,
    comfy_ab and peft layouts, with and without the constraint) and the Trainer's own forward at strengths 1, 1, 1 to
    within 1e-6; a bf16 file differs by bf16's rounding of the weight (below 1e-2).
  - `load_lora` on the unstripped file patches nothing.
- **Resume** compares the parts a kind has (rank only with a LoRA part, factor only with a LoKr part, block size only
  with an OFT part; the constraint may change, as for OFT). The LoRA tester, probes and races (LoRA, LoKr, OFT and all
  four combined kinds side by side) read the file back exactly.
- **Refused:** the same list as OFT + LoRA (kohya export, soups, post-hoc EMA, the intruder tool, sampling-only or
  training adapter use, loading a file of another kind).

</details>

- **Not tested on real weights.**

## HRA (`network_type: hra`)

New in 4.60.0: another adapter to race against LoRA, LoKr and OFT. **Never run on real weights here: there are no
likeness numbers yet.** HRA (Householder reflection adaptation; Yuan et al. 2024, "Bridging the gap between low-rank
and orthogonal adaptation via Householder reflection adaptation") ported from Hugging Face PEFT's `tuners/hra`
(Apache-2.0).

<details><summary>What it trains, precision, file, resume and refusals</summary>

- **What it trains.** `lora_rank` Householder vectors per layer (the rank must be **even**). The layer's weight
  becomes W times a product of r reflections: an orthogonal, rotation-type change of the layer's input side, like
  OFT's, which was the one confirmed gain on Krea 2.
  - It starts exactly at the base model (the vectors are paired so that they cancel) and keeps the weights' norms. Its
    parameters per layer are `in_features x r`, about half a LoRA of the same rank. It trains at scale 1: `lora_alpha`
    is ignored. There are no other new settings. Start the learning rate where OFT trains on that model (untested).
- **Precision.** HRA computes its small projections in fp32: in bf16 the shift it subtracts from each layer's input
  was mostly rounding noise near the start (measured: 820% error against 0.7% in fp32). At the layer's output, bf16
  training then rounds HRA's change exactly as much as a plain LoRA's (measured equal at every size of change).
- **The saved file is a plain LoRA.** `lora_down` / `lora_up` at rank r and alpha = rank, holding HRA's exact weight
  change, so it loads in ComfyUI, diffusers and every other LoRA loader with no new code, unlike OFT. It is exact for
  the base weights it trained on (the dequantized model the trainer loaded); on a base of another precision (trained
  on int8, used on bf16) the change is very slightly off.
  - The metadata carries `rulztrainer_network` = `lora` and `rulztrainer_trained_as` = `{"kind": "hra", "rank": r}`.
    For SDXL and Anima the file is kohya's plain LoRA layout, so HRA is allowed there (LoKr, LoHa, GLoRA and OFT are
    not).
- **Resume.** An HRA run continues only from its training state folder (`state_<step>/`, which also holds
  `adapter_native.safetensors` with the Householder vectors). Resuming from a saved LoRA file alone is refused: the
  file holds the weight change, not the vectors.
- **Refused with HRA** (the config says why): DoRA, LoRA dropout above 0, an odd rank or one below 2, the `hull`
  optimizer and a full fine-tune. Weight noise is skipped with a warning (as on OFT), and `oft_scaled_lr` and
  `lora_plus_ratio` do nothing (they act on OFT's blocks and on LoRA's up matrices).
- **Left out: PEFT's Gram-Schmidt option (`apply_GS`).** Measured here, it does not start at the base model (the
  step-0 change was 36% of the weight's size) and its gradient blew up.
- Source: the paper above and PEFT's `tuners/hra`. In a race: rows like `network_type=hra, lora_rank=16` next to an
  OFT row.

</details>

## LoHa and GLoRA (`network_type: loha` / `glora`)

Two more LyCORIS adapters, added as completeness options (new in 4.52.0; the Wizard shows their Rank, Alpha and DoRA
settings since 4.62.1). **Neither has been tested on real weights**: the CPU tests check the math against ComfyUI's
own formulas, and small saved files (both kinds, with and without DoRA) load in ComfyUI's own adapter code with the
same weight change; nothing has trained on a real model or been rendered in ComfyUI yet.

LoKr and DoRA tied a plain LoRA on Krea 2 ([test results](docs/experimental-test-results.md)), and LoHa is the same
kind of adapter as LoKr, so do not expect a gain. Source: LyCORIS (`lycoris/modules/loha.py`, `glora.py`); PEFT has
LoHa too. ComfyUI's weight adapters (`loha.py`, `glora.py`) read the files as saved; diffusers has no loader.

<details><summary>LoHa and GLoRA in detail</summary>

- **LoHa** (Hadamard product). Two rank-r pairs multiplied element by element: delta = ((w1_a @ w1_b) * (w2_a @ w2_b))
  x alpha / rank, so the change can reach rank r squared with twice a LoRA's weights. It uses `lora_rank` and
  `lora_alpha` like a LoRA.
  - Init as LyCORIS (no scalar): w1_b and w2_b normal(0, 1), w1_a normal(0, 0.1), w2_a zero, so the change is zero at
    step 0. The forward goes through the rank-r squared factors when that is cheaper than the full [out, in] change,
    else builds the change; gradients reach all four factors either way.
  - Keys: `<stem>.hada_w1_a` [out, r], `.hada_w1_b` [r, in], `.hada_w2_a`, `.hada_w2_b` and `.alpha`. Tucker
    (`hada_t1` / `hada_t2`, conv layers) is not written or read.
- **GLoRA.** A change that scales with the layer's own weight plus a low-rank part: delta = (W @ a1 @ a2 + b1 @ b2) x
  alpha / rank. It trains as `base(x + s a1 a2 x) + s b1 b2 x` (s = alpha / rank), so the frozen layer runs on a
  modified input, which works on int8 / fp8 / nvfp4 layers as they are; the bias is not changed.
  - Init: a1 and b1 kaiming-uniform, a2 and b2 zero. Keys: `<stem>.a1.weight` [in, r], `.a2.weight` [r, in],
    `.b1.weight` [out, r], `.b2.weight` [r, in] and `.alpha`. ComfyUI tells GLoRA's new and old layouts apart by shape
    and reads a square layer as the old one when the rank equals its size, so a GLoRA rank must stay **below the
    smaller side of every targeted layer** (a layer that cannot take it refuses the run with the module's name).
  - Because `W @ a1 @ a2` comes from the base weights, **a GLoRA file is exact for the base precision it was trained
    on** and slightly different when ComfyUI applies it to a base of another precision.
- Saved stems are LoKr's (`diffusion_model.<module>`, or `transformer.<module>` for the PEFT-layout families); the
  metadata carries `rulztrainer_network: loha | glora`, `ss_network_module: lycoris.kohya` and
  `ss_network_args: {"algo": "loha" | "glora"}` (+ `dora_wd` with DoRA). Kohya-layout families (SDXL, Anima) refuse
  both kinds, as they refuse LoKr.
- **DoRA** works on both (ComfyUI applies `dora_scale` to LoHa and GLoRA in `weight_decompose`, on the input axis this
  trainer writes). Their changes are built densely for the norm, once per forward, like a LoRA's norm but without the
  column-wise shortcut: expect the DoRA slowdown to be at least LoRA's.
- Where they differ from LoKr: LoHa and GLoRA use rank and alpha (alpha / rank scales them; `lr_alpha_scale` applies);
  LoRA+ and Keel's pairs do not (they go in the plain parameter group, like LoKr's); Hull refuses them. Weight noise,
  EMA, the configuration race (`network_type=loha` / `glora` rows), the sampling model, data parallel, block swap,
  `resume_from` and the Lora Tester (GLoRA on one device) handle them.
  - A LoHa file can be souped and post-hoc averaged (read as a rank r squared LoRA, saved as a LoRA) and used as a
    sampling-only `turbo_lora` / `sample_lora` or a training adapter; a GLoRA file cannot (its change needs the base
    weights), and neither can a Tucker LoHa.

</details>

## DeLoRA (`network_type: delora`, experimental, untested on real weights)

DeLoRA (Bini et al. 2025, "Decoupling Angles and Strength in Low-rank Adaptation") trains a LoRA's direction and its
strength apart. Each rank component is normalized by the norms of its own A row and B column, so only its direction
counts, and one number per layer, `delora_lambda`, bounds how large the whole change can get, scaled per input column
by the frozen weight's column norms.

The change cannot grow past that bound, so the paper expects less drift on prompts the training set does not cover;
PEFT's own image benchmark (below) did not show that. The math follows PEFT 0.22.0's `delora` tuner
(`rulztrainer/delora.py` credits it); the tests check the forward and the weight change against PEFT's own formula
line by line.

<details><summary>Settings, learning rate, file, resume, refusals and measurements</summary>

- **Settings.** `lora_rank` and `delora_lambda` (default 15, PEFT's). `lora_alpha` is ignored. Trained per layer:
  `delora_A` [r, in] (kaiming-uniform), `delora_B` [out, r] (zeros, so the layer starts unchanged) and one
  `delora_lambda`. The column norms come from the dequantized weight, so an int8 / fp8 base works (PEFT itself refuses
  quantized layers). `lora_dropout` is applied to the input, as PEFT's `module_dropout` is.
- **Learning rate.** B starts at zero and A / B are only directions, so a DeLoRA wants a much higher rate than a LoRA:
  PEFT's benchmark used 1e-3 where its LoRA used 1e-4. Start 10 to 100 times a LoRA's.
- **The saved file is a plain LoRA.** `<stem>.lora_down.weight` = A x column norms and `<stem>.lora_up.weight` = B x
  its per-component scale, so up @ down is exactly the trained weight change; alpha is written equal to the rank
  (scale 1). That holds in every format (ComfyUI, PEFT, folded, comfy_ab, kohya): any loader that reads a LoRA reads
  it, and the metadata says `rulztrainer_network: lora` plus `rulztrainer_trained_as` (kind, rank, starting lambda).
  - A soup or post-hoc EMA made from such files does not inherit that key.
- **Resume.** The LoRA file cannot continue a DeLoRA run (the converted factors lose lambda and the directions'
  scales). `state_<step>/adapter_native.safetensors` next to `lora.safetensors` holds the DeLoRA tensors and the
  column norms in fp32, and `resume_state` continues exactly from it; a state folder without that file is refused, as
  is `resume_from` with a DeLoRA run's LoRA file alone. Pulled and sent states carry the file too.
- **Refused.** `network_type: delora` with DoRA, a full fine-tune, LoRA+ (`lora_plus_ratio` > 1), Keel face gain with
  a Keel optimizer, the `hull` optimizer, races (a race row cannot be `delora`), and on SDXL and Anima (they take
  `lora`, `psoft` and `hra` only). Weight decay applies to every part, lambda included, as in PEFT; weight noise acts
  on A and B only.
- **Rendering.** The check run and the LoRA tester read the saved file as the plain LoRA it is. Probes, samples and
  remote renders of a running job use the DeLoRA wrappers' exact factors (the same numbers the file holds).
- **The change is lambda-sized from the first step.** Each component is normalized, so as soon as B has left zero (its
  column norms only have to pass PEFT's 1e-4 floor) the weight change is about lambda x ||W||_F / sqrt(rank x in) for
  random directions, whatever the learning rate: 0.24 x ||W|| on the CPU toy layer used here (256 in, 192 out, rank
  16, lambda 15), which is 0.064 x lambda, and the unit test checks that size at two very different B scales.
  - The learning rate then only turns the directions (and lambda itself, which moved by under 0.1 of its 15 in 100
    steps); it does not grow the change, so it is a rate of rotation, not of strength. So a lambda far above the
    default, or a layer with a small rank and a small input size, starts far from the base; lower lambda to make the
    change smaller.
  - Measured over 100 steps with Muon, NorMuon, AdamW, Adafactor, CAME, Automagic 3 and 4 (since removed), Keel (on
    Automagic 4) and Keel 3 on that layer (weight decay 0.01, a rank-4 target change): the size after step 1 is the
    same for all of them (0.063 to 0.064 x lambda), except Automagic 4 and Keel, whose first step moves nothing, and
    it drifts to 0.08 to 0.14 x lambda by step 100 as the directions align. All stayed finite.
- **PEFT's own image benchmark** (FLUX.2 Klein base 4B, 750 steps, one run each, a DreamBooth-style "cat pillow" set):
  DeLoRA (rank 32, lambda 15, lr 1e-3) test DINO similarity 0.539 and drift 0.461, against LoRA (lr 1e-4) 0.697 /
  0.262 and OFT 0.708 / 0.262.
  - Drift is (1 - the DINO cosine similarity between base and adapted images for unrelated prompts) / 2, so higher
    means more change to unrelated prompts; DeLoRA's validation score at step 700 was 0.665, so a single run is noisy.
    Nothing here has been run on real weights in RulZ AI Trainer.

</details>

## PSOFT (network_type: psoft)

**Not yet tested on real weights.**

PSOFT (principal-subspace orthogonal fine-tuning) follows the [paper](https://openreview.net/forum?id=FSHrinMArK) and
PEFT 0.22.0 (`peft/tuners/psoft`). At the start, an SVD finds each targeted layer's top-r singular directions. Those
directions stay frozen; training learns an r x r rotation and optionally two scale vectors of r values, about r² + 2r
trained values per layer.

It is an orthogonal method like OFT, the one adapter with a confirmed gain on Krea 2 (see
`docs/experimental-test-results.md`). PSOFT is limited to each layer's top-r directions, which may be too narrow to
learn a new face; a live test would show it.

<details><summary>File, resume, refusals and what works</summary>

The saved file is an exact plain LoRA of rank r that loads wherever LoRA does, including ComfyUI, PEFT and kohya. It
is exact for the base weights it trained on and can be slightly off with another base precision. `lora_alpha` has no
effect: the file's alpha is its rank. The `rulztrainer_trained_as` metadata records that it was trained as PSOFT.

- Continue a run only from its state folder with `resume_state`; the folder holds `adapter_native.safetensors`.
  `resume_from` a saved LoRA is refused.
- Races refuse PSOFT: race it as separate runs. DoRA, LoRA+ and fine-tune are also refused with PSOFT, and so is
  `keel_face_gain` with a Keel optimizer (the face-token gain reads a LoRA pair's gradient and PSOFT has no pair; set
  it to 0).
- Keel's gauge preconditioner has nothing to do either, so there Keel is Automagic's step (the log says so).
- Hull is refused too, as for every adapter but a plain LoRA.

What works as for a LoRA:

- the in-run weight average (EMA) and the post-hoc average (exact, because every file's down matrix is the same frozen
  basis);
- weight noise (on the rotation only);
- samples and probes (the basis travels with the LoRA state to the sampling model, the probe workers, the
  data-parallel copies and a remote render, so no SVD runs there);
- a quantized base (its dequantized weights are used for the SVD);
- LoRA Isolation and the block audit;
- every optimizer except Hull (AdamW, Adafactor, Muon, NorMuon, CAME, Automagic and Keel step the rotation in a CPU
  check; none has run on a real model).

The LoRA test and seed soups treat a PSOFT file as the plain LoRA it is, next to other LoRA files of the same rank and
layout. A remote render or a probe worker is sent the frozen basis (fp32, rank x (in + out) per layer) with every
state, so its payload is about twice a LoRA's.

The VRAM plan counts the rotation and the basis. A layer whose smaller side is under the rank gets that side as its
rank.

</details>

<details><summary>How long the SVD takes</summary>

Every targeted layer takes an SVD at the start of a fresh run, and its total time is logged. On a busy CPU, lowrank
took 2.6 seconds for one 3072 x 3072 layer at rank 32 and 13.5 seconds for a 12288 x 3072 layer.

A 12B model with about 200–300 layers at rank 32 would take roughly 2–15 minutes on CPU. The trainer runs the SVD on
the GPU when there is one; this is expected to be far faster, but has not been measured. Full SVD is exact but much
slower: 144 seconds for one 3072 x 3072 layer on CPU.

</details>

| Setting | Default | Meaning |
| --- | --- | --- |
| `lora_rank` | 16 | Number of singular directions per layer, capped at its smaller dimension. |
| `psoft_svd` | `lowrank` | Fast approximate SVD; `full` finds the exact directions. |
| `psoft_svd_niter` | 10 | Power iterations for the lowrank SVD; more improves its approximation. |
| `psoft_scales` | `true` | Train the two scale vectors along with the rotation. |
| `psoft_orthogonal` | `true` | Keep the rotation orthogonal with Cayley. False uses I + rot, a free matrix. |

## NoRA (`lora_init: nora_init` and `nora`, 5.34.0)

NoRA (Normalized Low-Rank Adaptation, arXiv 2608.31036; the authors' code github.com/Joluck/NoRA, MIT) normalises a
LoRA's `lora_down` (A, `[rank, in]`) so that each input column has length 1 over the rank dimension:
`Norm(A) = A / (||A||_col + 1e-6)`. The authors measured it on language models only. It is not yet measured in RulZ AI
Trainer, so race it before relying on it.

- `lora_init: nora_init`: A is normalised once, right after the usual random start. From then on it is an ordinary LoRA.
- `lora_init: nora`: the raw A stays the trained parameter, and every use of it takes Norm(A), with gradients through
  it. Every LoRA file holds Norm(A), B and the unchanged alpha: a normal LoRA that loads anywhere.

**Use a much lower learning rate.** Norm(A) is much larger than the usual random A, so the same learning rate changes
the model far faster: about `sqrt(3 x in / rank)` times, roughly 34 times at rank 16 on a layer with 6,144 inputs. For a
LoRA that trains at 1e-4, try 3e-6 to 1e-5, with alpha = rank (the authors' advice; nothing enforces it). The run logs
this once; no learning rate is changed for you.

<details><summary>What is refused, resume and races</summary>

- Both need `network_type: lora` (DoRA is fine) and are refused for a fine-tune.
- `nora` is also refused with the Keel optimizers and Hull, the Wan 2.2 A14B expert pair, `resume_from` (a finished file
  no longer holds the raw A: use `resume_state`), `weight_noise_mode: absolute` when weight noise is on, and in a relay
  race whose rows are not all `nora`.
- A training state of a `nora` run holds the raw A in `adapter_native.safetensors` and continues only as a `nora` run,
  whatever `resume_force` says.
- **Races.** Put `lora_init` in a row ("LoRA start" group). Rows with one seed share the random draw, so `default`,
  `nora_init` and `nora` rows differ only in what is done with it.
- The saved file records its start in `rulztrainer_lora_init`, and the model card gets one line.

</details>

## EVA start (`lora_init: eva`, 4.54.0)

A plain LoRA starts with `lora_down` (A) random and `lora_up` (B) zero. EVA (Explained Variance Adaptation, arXiv
2410.07170) starts A from the data instead. Before step 1 a short pass over your real training pictures forwards a few
batches with no gradient and collects the input of every LoRA layer; an incremental PCA finds the directions that
input varies in most, and each layer's `lora_down` starts as its top directions.

`lora_up` is still zero, so step 0 is the base model, and the saved file is a normal LoRA that loads anywhere. The
base weights are never touched (unlike PiSSA, which rewrites them: PRISM-LoRA measured PiSSA diverging on diffusion,
FID 450-500, while EVA only sets A). The PCA is ported from PEFT's EVA (Apache-2.0).

<details><summary>Settings, rank redistribution, cost, races and files</summary>

- **Settings.** `lora_init: eva` (LoRA only; refused with every other `network_type` (LoKr, OFT, LoHa,
  GLoRA, ...), a fine-tune and the Wan 2.2 A14B expert pair; DoRA is fine).
  - Ignored while `lora_init` is `default`: `eva_batches` (32, the most batches read; the pass stops sooner when every
    layer has settled, and needs at least 2), `eva_rho` (2.0, 1 to 8), `eva_tau` (0.99: a layer has settled when the
    cosine between its directions and the previous batch's reaches this) and `eva_whiten` (false: divide each
    direction by the square root of its singular value).
- **Rank redistribution.** With `eva_rho` above 1 a layer may take up to `round(lora_rank x eva_rho)` directions and
  the total rank is shared out between the layers by how much variance each direction explains: the total (and so
  about the number of weights) is the plain run's, but the ranks differ per layer.
  - `alpha` follows each layer's rank (alpha x rank / lora_rank), so every layer's scale alpha / rank is what you set.
    **Deliberate change from PEFT:** every measured layer keeps at least rank 1 (PEFT can give a layer rank 0).
    `eva_rho: 1.0` keeps every layer at `lora_rank` and only moves A.
- **Shared inputs.** q, k and v read one tensor: they share one PCA and get one rank, found by tensor identity (or
  equal content) in the first forward.
- **Layers it could not measure** (no forward reached them, or fewer input rows than directions) keep the default
  start at the base rank and stay out of the rank budget; the log counts and names the first few. More than half
  unmeasured stops the run with an error. A layer measured but not settled in time starts from what it has, with a
  warning (PEFT raises).
- **The pass does not change training.** It has its own batches, noise and random streams (seeded `seed` plus a fixed
  offset), so the training batches, noise levels and the random stream are the same as in a default run. It runs once,
  after the adapter, block swap and model split are in place and before the optimizer and any compile.
  - On resume it is skipped (the LoRA's own weights carry on; a resumed EVA run takes the per-layer ranks from its
    file or state folder, so resume an EVA LoRA with `lora_init: eva`). A default run's LoRA, config and files are
    byte for byte what they were; an EVA file adds `rulztrainer_lora_init` (JSON: rho, whiten, tau, batches) and the
    PEFT metadata's per-module `rank_pattern` and `alpha_pattern`. The model card gets one line.
- **Cost.** At most `eva_batches` forwards with no gradient (the training forward without the backward: seconds to a
  few minutes), and the pass holds one batch of layer inputs at a time (rows capped at 8192 per layer): the log
  reports the seconds and the extra peak memory. An out-of-memory stops the run (smaller `batch_size`, a lower
  resolution or `block_swap` leave room) rather than starting without EVA.
- **Races.** Put `lora_init`, `eva_batches`, `eva_tau` and `eva_whiten` in a row ("LoRA start" group). One pass serves
  every EVA row (each layer takes the most directions any row needs), and the rows must use `eva_rho: 1.0`:
  redistribution gives per-layer ranks, which rows that share one pass cannot have (try it in separate runs).
  - A seed row (`seed`) still gets the same EVA directions: only a plain row's A is random per seed. Non-EVA rows are
    bit-identical to a run without EVA.
- **Files with per-layer ranks.** Saving, the LoRA tester and check run, soups, post-hoc EMA, the sampling model,
  probes and data-parallel replicas all handle them; ComfyUI reads them as written (checked on a mixed-rank file in
  the comfy, peft, folded, comfy_ab and kohya formats: exactly the trainer's own weight change).
  - Post-hoc EMA without a rank saves every layer at the largest rank among the inputs (a bigger file, nothing lost);
    give it a rank for a smaller one.

</details>

- **Not yet tested on real weights.** The evidence for EVA is from language models (the paper's main results are
  language generation and understanding, plus image classification); nobody has published it on a diffusion
  transformer, and this has been run only on tiny models in the tests. Treat it as an experiment: race it against the
  default start on your own data.

## LoRA Isolation (`isolation`)

A character LoRA spreads its subject onto other people: strangers in the background, a friend beside them, a crowd.
`isolation: true` keeps the subject to its trigger, after Fizgig's LoRA Isolation. Fizgig measured it on Krea 2, two
people in one LoRA, 50 split pictures of a carefully described stranger next to the subject, each face scored with
ArcFace:

| | Normal LoRA | LoRA Isolation |
|---|---|---|
| Strangers that read as the subject | 48 of 50 | 0 of 50 |
| How much the subject looks like themselves | 0.77 | 0.78 |

Unmeasured here. Its parts:

<details><summary>The five parts</summary>

1. **DOP** (Differential Output Preservation, from Ostris's AI-Toolkit). Every `dop_every` steps (2), each picture
   whose caption names a subject also trains on a freshly noised copy, with the subject swapped for its class phrase,
   held to what the model predicts there with the LoRA at 0, at `dop_weight` (2). Without the trigger the LoRA learns
   to change nothing.
   - A caption that opens with the subject's word (or `photo of` it) and then says what the subject is only loses the
     word: `gweltman, a young man walking` becomes `a young man walking`. Before 5.29.0 it became `a man, a young man
     walking`, which names two people. What that did to a finished LoRA is not measured.
   - In doubt the word is swapped as before: `gweltman, an old man behind him` becomes `a man, an old man behind him`, and
     `rexodog, a red dog leash` becomes `a dog, a red dog leash`. A second man the caption does not place (`gweltman, an
     old man with a cane`) still reads as the subject. Write `gweltman and an old man with a cane`.
   - The log shows the DOP loss. On MiniMax H3 and P-H3-Image both passes see the same silent-audio rows (since
     4.47.0; before, each drew its own noise, so the DOP target held a difference in the audio context the LoRA could
     not remove; the region prior and the training maps' effect maps had the same mismatch).
2. **Several subjects**, one per dataset, each with its own trigger (the Dataset rows' *Trigger*, or `trigger:` on a
   `datasets` entry). Two faces learned side by side teach the LoRA that a face belongs to one trigger, not to the
   class, so a second person helps; Fizgig recommends one even for a LoRA of one person. `isolation_balance` repeats
   smaller subject datasets so each trains about as often as the largest.
3. **The fused trigger.** `gwelt, a man` trains as `gweltman` (the caption files are never changed). The plain " man"
   token is shared by every other man; joined to the trigger it becomes a different token, so the subject's look does
   not attach to it.
   - **Prompt with the joined word** (`gweltman at a cafe`); the sample and probe prompts are rewritten for you, and
     the log names the word. The class comes from the dataset's *Is a* (`class:`), else (with one dataset) from
     **Subject is a** (`isolation_class`), else from the captions' "<trigger>, a [young] man". When the tokenizer splits
     the joined word so the class word is no longer a whole token (`zk | re | ab | oy`), the log warns: a trigger ending
     in a consonant cluster joins better.
   - A trigger that already ends in a class word (`gweltman`) is used as written. When most captions open with another
     class (`emmaroman, a woman in red`), the ending is chance and it is joined as usual (`emmaromanwoman`). One odd
     caption is not enough: they must be more than a third of the captions with the trigger. A class you set yourself
     wins over the captions.
4. **Side-by-side pairs.** Each person gets `isolation_pairs` (16) 1024 x 512 pictures: one of their photos, cropped
   around the face, next to one of 32 generated strangers (8 ethnicities, men and women, 20s to 50s;
   ShootTheSound/fizgig-multi-person-strangers, CC BY 4.0, pinned, downloaded once into `models/`), side at random,
   captioned stranger first: `an Indian man in his 30s on the left, and gweltman on the right, a split-screen diptych
   of two separate close-up portraits`.
   - The text encoders are causal, so words before the trigger stay clean of it. They train at `isolation_pair_weight`
     (2) times the loss and are never flipped (left and right are in the caption). Prompt two subjects together with
     their fused trigger words, as before.

   Since this version the pairs follow Fizgig's fix of 24-25 November 2026 (no setting, on for every Isolation run).
   Fizgig found that LoRAs learned the old pairs as what two people together look like and drew them split down the
   middle.

   - The new caption ending says the halves are two separate portraits: on Anima (two characters, 80 epochs, 42
     renders each) the second character kept her own eyes and clothes, where with the old ending she often took the
     first's.
   - The stranger's background is also left out of the loss: each pair has a loss mask (`pair_NN-mask.png`, beside
     `pair_NN.png`) that is the stranger's person mask on the stranger's half and all white on the subject's half, so
     the stranger's own background no longer trains.
   - The mask works with or without `region_weights`, and the pair's weight keeps its meaning (the mask is scaled to
     mean 1 per picture). The strangers set is pinned to a newer revision that has the 32 masks, so it is downloaded
     again once (32 small files more). Existing side-by-sides rebuild once at the next start, so a run continued
     across the update trains on the new pairs from that point.
5. **What a subject is** (*Kind*, `kind:`). A person gets the fused trigger and the pairs. An animal or thing
   (`rexodog`) gets the fused trigger only. A style keeps its trigger as written and drops it from the trigger-free
   caption, so the look appears only when called.

</details>

With one dataset, `isolation_class` (**Subject is a**) and `isolation_kind` (**Kind**) say what the subject is, unless
its row has a class or a kind of its own. With several datasets only the rows count. Before 5.29.0 the two boxes did
nothing in a run started from the page. A resumed run keeps the joined word it was trained on, whatever the boxes say
now: the log names both, and a new run takes the new one.

A dataset without any trigger trains as it is, not as a subject. In a short Krea 2 test on a 16 GB card a step with a
DOP pass took about twice as long as one without (an extra forward without gradients and one with); Fizgig reports
about 1.5x over a run. Not with a fine-tune or a `race_parallel` race.

### Per-person likeness checks

When you train two or more people in one LoRA Isolation run, a single likeness check mixes their reference photos
together: a render of person A that looks like person B still scores well.

With `likeness_per_person: auto` (the default), per-person checks switch on whenever `isolation` is on, you have two
or more people (`kind: person`), and probes are active (`probe_every` above 0 with face or body references). Runs with
one person (even alongside a style or thing) use the standard single check. Set `likeness_per_person: off` to keep the
single mixed check for comparison. A resumed run stays in the mode it started with.

<details><summary>References, prompts, tracking, decisions and probe time</summary>

- **References.** You do not build separate reference lists. The **Face ref** and **Body ref** files (`face_refs`,
  `body_refs`) you tick are assigned automatically by which person's dataset folder holds them. Training refuses to
  start if a reference sits outside every person's folders, or if any person has neither a face nor a body reference.
- **Probe prompts.** By default, each person's face and body probe prompts come from the run's probe prompt with that
  person's fused word swapped in (so each person keeps their own class word). To override this, set **Face probe
  prompt** (`probe_face_prompt`) or **Body probe prompt** (`probe_body_prompt`) on the dataset row.
  - Datasets of the same person must not set different prompts. A preset picked without a run trigger word reads "the
    character, ...": since 4.30.0 that becomes each person's fused word. Keep the rest of the run's prompt generic ("a
    person"), because every person's copy gets the same words. If the run's prompt names no person and has no "the
    character", you must fill in each person's own prompt.
- **Per-person tracking.** Each person gets their own 0-100 scale (own step-0 floor and reference ceiling), their own
  line on the **Monitor** likeness graph, and their own `<job>_best_<person>.safetensors` file next to
  `<job>_best.safetensors` when `likeness_track_best` is on.
- **Run-wide decisions.** The run's best checkpoint (`<job>_best.safetensors`), early stop, learning-rate control,
  likeness curriculum, and resolution step-up all follow the weakest person's smoothed combined score.
- **Bleed table.** Every probe also scores each person's renders against the other people's face references. The
  **Monitor** and run report show this bleed table so you can spot cross-bleed; it is display-only and decides
  nothing.
- **Probe time.** Each probe renders and scores every person, so probe time grows with the number of people (two
  people take about twice as long per probe).

</details>

- **Current limits (v1).** Training refuses to start in per-person mode if you combine it with identity loss, identity
  alignment, reward fine-tuning, self-training, second-GPU probes (`probe_async`), in-process races, seed soup, probe
  noise checks, block audits, or the `anchored` body score. Probes render locally instead of on a remote render helper
  (samples still render remotely). **Fleet** races on vast.ai still work because each instance runs its own job.

| Setting | Default | What it does |
|---|---|---|
| `likeness_per_person` | `auto` | `auto` enables per-person checks for 2+ people with Isolation and probes on; `off` keeps the single mixed check. |
| `probe_face_prompt` (dataset) | empty | Optional per-person headshot probe prompt on a `datasets` entry (**Face probe prompt**); empty derives from the run's prompt. |
| `probe_body_prompt` (dataset) | empty | Optional per-person full-body probe prompt on a `datasets` entry (**Body probe prompt**); empty derives from the run's prompt. |

## Regularisation dataset (`reg_dir`)

For a LoRA that changes too much besides its subject: plain prompts drift toward the subject, or the whole look of the
model shifts. `reg_dir` names a second folder of ordinary pictures of the same kind of thing (other people for a
person, other characters for a character, other pictures in the genre for a style), and they train beside the
datasets, so the model's idea of that kind of thing is held in place while the subject trains.

After Fizgig's Regularisation dataset (November 2026). **Unmeasured**: Fizgig published no numbers for it and no run
here has compared a LoRA with and without one, so treat it as something to try, not as a known gain.

<details><summary>A new dataset clears the last run's subject settings</summary>

**A new dataset clears the last run's subject settings (since 4.61.0).** On the Train tab, ticking a dataset when none
is ticked and it was not among the last picks (you replaced the folder) sets the regularisation folder and its
settings, LoRA Isolation and its settings back to their defaults, empties the subject description of the preset prompts
(`probe_subject`) and drops face and body reference lines that are not inside a picked folder, with a note saying what
was cleared.

The trigger word is not cleared, because you may have typed the new one before ticking the folder. The note names the
one that is set ("The trigger word is still 'anna1'"), so change it if it is the last subject's.

Adding a second folder beside a ticked one, ticking the same folder again, Reset, the wizard, a loaded config, a queue
entry and the settings restored when the page opens change nothing. Ticking the new folder before unticking the old
one counts as adding a subject, so nothing is cleared then.

</details>

| Setting | Default | What it does |
|---|---|---|
| `reg_dir` | empty (off) | The folder, its sub-folders included. |
| `reg_weight` | 1.0 | Loss weight of its pictures. 1 trains them as firmly as the subject's; lower makes them a lighter anchor. |
| `reg_caption` | empty | The caption of a regularisation picture that has none (no file, an empty file, or an empty JSON caption), for a bulk folder of one kind of picture, e.g. `a woman`. Wrapped as the model's family wraps a caption read from a file. Empty keeps the stop at the start. Use no trigger word in it (the log warns once if you do). The log says how many pictures used it. After Fizgig (2 Dec 2026). |
| `reg_per_epoch` | -1 | How many of them an epoch trains on: -1 as many as the subject's pictures (repeats and crops counted), 0 all of them, N that many. Never more than the folder holds. Each size bucket keeps the whole part of its share; the places left over are drawn again each epoch (since 4.7.0), so a bucket worth less than one picture still trains, in proportion. Before 4.7.0 such a bucket never trained. |

<details><summary>Pictures, epochs, steps, caches, limits and vast.ai</summary>

- **The pictures.** Real pictures, not ones the model made (those teach it its own mistakes). Every picture needs a
  caption that describes it; the run stops at the start, before anything loads, and names the pictures without one. A
  caption that uses a trigger word of the run is warned about in the log: that picture teaches the trigger what it
  shows.
- **Each epoch takes a share.** Every size bucket of the folder gives a fixed count per epoch, the next pictures of a
  shuffled pass through it: the whole folder comes up before any picture comes up again, and none twice in one epoch.
  They batch together with the subject's pictures of the same size.
  - With several training resolutions a picture's copy at each resolution counts on its own, as the subject's do. A
    resumed run and a new resolution stage start a new pass.
- **Steps are shared.** A run is counted in steps, so with the default share half of them train regularisation
  pictures and the subject gets half the steps it would get without the folder. The log says the share at the start
  ("50% of the steps go to regularisation pictures"); raise `steps` to give the subject as many as before.
- **They train whole and plain.** Their own captions with no trigger word, never dropped (a dropped caption trains on
  the trigger word alone, which would teach the trigger that picture). No crops, region weights, identity loss,
  attention localization or look warm-up.
  - The per-image loss watch never records, throttles or excludes them, the region watch does not read them, and
    nothing that reads the subject sees them: face analysis, held-out photos, the look filter, likeness references,
    the copy check, training maps, self-training's cap.
- **Caches.** Latents go to the folder's own `.rulz_cache` (reused by every run that names the folder); captions to
  the run's text cache with the others. Video files in the folder are left out.
- **Not with** LoRA Isolation (both hold everything but the subject in place, in different ways: pick one) or a full
  fine-tune. A race shares the folder and its weight across its configurations; each configuration walks its own pass
  through it, seeded like the others'.
- The folder must be apart from every dataset: not a dataset itself, not inside one, not around one.
- **In the WebUI:** the *Regularisation dataset* section of the Train tab (under Likeness): the folder, the loss
  weight and the pictures per epoch.
- **On vast.ai:** a run queued through the fleet sends the folder along when `reg_dir` is a full path on this
  computer: it lands in `datasets/<folder name>` on the instance like a dataset, and the run reads it there.
  - Give it another name than the dataset folders sent with it (the fleet refuses two of one name). A relative
    `reg_dir` is taken as a folder the instance already has, and so is one given with `--set reg_dir=...` (a `--set`
    value is applied on the instance as typed, as for a dataset).

</details>

Checked here on the CPU only (the scan, each epoch's share, and a run on a tiny model). Never run on a real model or a
GPU, and the fleet's sending of the folder never on a real instance.

## Full fine-tune, then extract a LoRA (`finetune`)

A LoRA confines every update to a few directions, so concepts compete for them and pull pose, framing and lighting
along with the likeness. `finetune: true` trains the target layers' own weights instead (after Fizgig's fine-tune).

Fizgig measured on Krea 2: a LoRA *extracted* from a fine-tune beat one *trained* at the same rank on the same
dataset, and rank 64 was indistinguishable from the full 26 GB checkpoint at about 0.5 GB. The full-rank phase does
the work; extraction is one SVD per layer. Unmeasured here.

<details><summary>Learning rate in the wizard</summary>

**Learning rate in the wizard.** A fine-tune is recommended 1e-5 with Adafactor, except Z-Image and MiniMax-H3-Image,
which get 5e-5 with Adafactor (also after Fizgig; the Train tab's check does not warn about those two).

- For MiniMax-H3-Image, Fizgig's pod test (a 53-photo person set at 0.25 MP) found 3e-5 kept the pictures clean but
  barely moved the face in 6 epochs, and 5e-5 had the face by epoch 4: 5e-5 is its Fine-tune preset. Not tested in
  RulZ AI Trainer. A LoRA on that model is not changed.
- Since 4.148.0 **FLUX.2 Klein** (9B and 4B) fine-tunes at 2e-6: in the training community's logs a Klein full
  fine-tune learned at 1e-6 (slowly: about 25k steps for 250 pictures) and failed at 1e-5 (OneTrainer's maintainer);
  2e-6 lies between, and the Train tab's check does not warn about it either. Not tested in RulZ AI Trainer.
- The same logs hold almost no other full fine-tunes with settings and a result, so every other model keeps the values
  above.
- (They also confirm two things this fine-tune already does: plain bf16 weights lose small updates, which the fp32
  windows and bf16 deltas avoid, and a large fine-tune loses detail in a low-rank extraction: raise
  `finetune_extract_ranks` for a fine-tune of many concepts.)

</details>

<details><summary>How it fits one card</summary>

**How it fits one card.** The model stays as it was loaded (its int8 / nvfp4 trunk, or bf16). The target layers (the
same `lora_targets` / `lora_blocks` / `train_text_embedder` as a LoRA's) are grouped into *components*, one Linear
name across every block (every block's attention query, say), and the components are packed into *windows* of what the
card holds.

- One window at a time is swapped up to fp32 weights (gradients and optimizer state only for that window; the forward
  runs in bf16), trained for `finetune_rotate_epochs` epochs, and swapped back: its update is kept as a bf16 *delta*
  in RAM, at the delta's own precision, so a small update is never rounded away, and the trunk's layer is re-quantized
  from original + delta.
- A *cycle* of windows trains every component once. The original quantized weight of every trained layer stays in RAM
  too, so each delta is always against the exact base the model loaded with and the trunk never accumulates
  re-quantization error.

</details>

<details><summary>Anchor, windows and stepping in the backward pass (that last one never run on a GPU)</summary>

- **Held near the original** (`finetune_anchor`, 0.01).
  - After every step the trained weights move lr x `finetune_anchor` of the way back toward the original model's: w -=
    lr x anchor x (w - original), decoupled like AdamW's weight decay. This is the bounded drift of "Preserve and
    Personalize" (Kim et al., ICLR 2026), whose full fine-tune of Stable Diffusion 1.5 held near its base this way
    scored above an unheld one in likeness (DINO 0.639 vs 0.603) and prompt-following (CLIP-T 0.298 vs 0.279).
  - The optimizer's own `weight_decay` is off for a fine-tune: it would shrink the model's weights themselves toward
    zero (it did before v1.9.0). The original weights of the window that trains stay on the GPU in their own format (1
    byte per weight for int8, 2 for bf16; the window plan counts 2). 0 turns it off.
- **Windows.** Planned at launch from the free VRAM after the model loads, less an activation reserve
  (`finetune_reserve_gb`, default 3 GB + 3 GB per megapixel), at 10 bytes per weight with adafactor (fp32 weight,
  gradient, bf16 copy; 7 with `finetune_step_in_backward`, below; 18 with adamw).
  - A component larger than a window is cut into block ranges. `finetune_window_gb` sets the window size by hand. The
    log lists the plan. Each window change logs the GPU memory in use with no window up ("window 3 of 4 (...) from
    step 174, 6.8 GiB in use on the GPU"): it should be about the same at every change.
  - With `finetune_window_gb` at 0 (auto) the plan is checked once, at the first window change: the trainer measures
    what window 1 really took (its peak reserved memory less the memory held with no window up, per weight, plus 4
    bytes for Keel's lookahead anchor when that was not yet there) and packs the other windows again into the memory
    free at that moment less 8% of the card.
  - The new plan is used when it has fewer windows, or when a planned window would not fit the measured cost;
    otherwise the plan stays. The log shows the measured bytes per weight, the limit, and the old and new window
    counts. A typed `finetune_window_gb` is never changed.
- **Stepping in the backward pass** (`finetune_step_in_backward`, off; adafactor only; new in 4.49.0). Each layer is
  stepped as soon as the backward pass has finished its gradient, and the gradient is freed there, so a window's fp32
  gradients (4 bytes per weight) are never all on the card at once; a 2-D weight is also stepped a slice of rows at a
  time (32M numbers a slice), so the step's own temporaries stay small.
  - The window plan counts 7 bytes per weight instead of 10, so the windows are larger and a cycle has fewer of them.
    That 7 is an estimate: on a CPU stand-in of the fine-tune's layers (400M weights) the peak was 6.7 to 6.9 bytes
    per weight, against 9.1 to 10.4 for the stock step; at the first window change the auto plan measures the real
    cost as usual.
  - The update is the same Adafactor (factored second moment, its own clip of each layer's update to RMS 1, the anchor
    and the lr schedule as before): a CPU test matches transformers' Adafactor step for step, and a tiny fine-tune
    ends where a stock one with `max_grad_norm: 0` does.
  - After ai-toolkit's fused Adafactor (Ostris, MIT; commits 79e7881 and e811eda). What it costs, all because each
    layer's step is over before the next layer's gradient exists:
  - no `max_grad_norm` clip (the norm of all the gradients is only known once the last layer has stepped); the log
    warns of this at launch;
  - `gradient_accumulation` must be 1 (the config refuses more; raise `batch_size` instead);
  - a layer whose gradient is not finite sits that step out while the others step; the log names how many, and it
    counts toward the run's limit of steps in a row that are not finite;
  - a step whose backward pass runs out of GPU memory part way keeps the layers it already stepped: the retry steps
    only the others;
  - `per_image_lr` weights each image's loss instead of scaling the step's learning rate, as at a batch size above 1.

  Never run on a GPU or a real model: the measurements and tests are CPU ones. Compare a short run against plain
  adafactor before relying on it.

</details>

<details><summary>Fixes by version</summary>

- **Fixed in 4.12.1: the last window staying on the GPU at a window change.** The train loop's learning-rate reader
  still named the old window's optimizer until the new window's first step, so the old window's fp32 weights (4 bytes
  per weight, 11.6 GiB for a 3.12B-weight window) sat beside the new window for that step, and the "in use on the GPU"
  figure in the log moved with the last window's size.
  - It also made 4.12.0's re-plan read too little free memory, so that it would not have reduced the windows.
- **Fixed in 3.22.1: windows piling up on the GPU.** Up to 3.22.0 a window's optimizer was still held while the next
  window came up, and Keel's (and Automagic 3's) gradient hooks tied it to its weights in a loop that only Python's
  occasional full garbage collection undid.
  - Each window change could leave the last window's weights on the card: on Qwen-Image 2.1 (int8, 48 GB card, Keel)
    about 7.5 GiB more per change, and the fourth window ran out of memory at its first step.
  - The old optimizer is now let go first (its hooks removed, its state dropped) and only what the next window takes
    over (Automagic's adapted lr and sensitivity reference) is kept. Checked on the same setup: 6.8 GiB in use at
    every window change over two cycles and a save, 41.4 GB peak.

</details>

<details><summary>Measured size, saves, deltas and learning rate</summary>

- **Measured here.** MOSS-Image int8 on a 16 GB RTX 4060 Ti at 0.25 MP, every target, adafactor: 4.76 B weights in 10
  windows (q, k, v, o whole; up-gate in 4 block ranges; down in 2), 13.1 GB peak, about 1.4 s per step. RAM: about 2
  bytes per trained weight for the deltas plus the original quantized copy (MOSS: 10 + 5 GB; Krea 2: 24 + 12 GB).
- **Saves** extract a LoRA per rank in `finetune_extract_ranks` (default `[64]`; a second rank gets `_r<rank>`), in
  the family's usual LoRA format with alpha = rank, at cycle boundaries (`save_every` waits for the cycle to end, so
  every saved file has each component trained alike; the best-likeness checkpoint extracts at once). Samples and
  probes render the fine-tuned model itself, with the turbo LoRA as usual; `sample_model_path` is ignored.
- **The deltas.** `finetune_save_delta: true` also writes `<job>_finetune.safetensors` (bf16, 2 bytes per weight: 9.5
  GB for all of MOSS): the fine-tune's state. `finetune_resume: <that file>` continues from it, and
  `python -m rulztrainer.extract_finetune <that file> --rank 32 64 128` extracts at other ranks without the model.
  - **Continuing with fewer layers** (other `lora_targets`, fewer `lora_blocks`, for example an attention-only finishing
    pass): the file's other layers keep their changes. They stay in the model, do not train, are not pulled back by
    `finetune_anchor`, and go into every later save and extracted LoRA. They cost 2 bytes per weight of RAM. The log
    says how many and which. Older versions left them out without a word, and the next save lost them.
    - The saved files' `rulztrainer_config` and `ss_blocks` then name the targets and blocks of every layer in the file.
      A LoRA run that continues from it (`resume_from`) with `lora_blocks` empty therefore trains all of those blocks.
      **Test LoRAs** renders every layer too.
  - A layer of the file that this model does not have, or has in another size, is left out and named in the log.
- **Learning rate.** The weights themselves move, not an adapter: Fizgig measured 1e-5 on Krea 2 (1e-4 trains but
  overcooks) and 3e-5 for larger-weight models. The WebUI's switch sets 1e-5 with adafactor and warns above 5e-5. Runs
  are long: one cycle is one true epoch of the whole model.

</details>

- **Not with** a race, data parallel (`model_split` is fine), torch.compile, the weight average, training states,
  `resume_from` or the region prior; rank, alpha, the adapter kind, LoRA+ and dropout do not apply.

## Preview recipe: Fizgig or Classic (`preview_recipe`)

Since 5.32.0 a new setup renders its samples and likeness probes the way [Fizgig](https://github.com/shootthesound/Fizgig)
renders its previews (compared with its commit b1d698e of 27 December 2026): the same preview models and LoRAs,
strengths, steps, CFG, sampler and default negative prompt. Likeness probes use the same recipe as samples, at Fizgig's
preview size. Sample sizes stay this trainer's own.

| Model | What renders the previews and probes | Steps | CFG | Probe size |
|---|---|---|---|---|
| MOSS-Image | the model with its turbo LoRA at 0.6 and Fizgig's SFT look LoRA at 1.0 (a new download, on Base) | 8 | 2 | 1024 |
| Krea 2 | Raw with its turbo LoRA at 0.7 | 10 | 1 | 1024 |
| Qwen-Image 2.1 | its turbo LoRA, as before | 8 | 1 | 1024 |
| MiniMax H3 | larryvrh's turbo LoRA v4 at 0.75 (a new download) | 6 | 1 | 768 |
| SDXL | the model itself, no turbo LoRA, DPM++ 2M SDE Karras (Euler on a zero-terminal-SNR model): slower than before | 30 | 3 | 1024 |
| Anima | Anima Turbo as the sampling model (a second model to download) | 10 | 1 | 1024 |
| Z-Image Base | Z-Image Turbo as the sampling model (a second model to download) | 8 | 1 | 1024 |
| FLUX 3 Klein Base | the distilled Klein as the sampling model (a second model to download; gated: accept its license on Hugging Face first) | 16 | 1 | 1024 |
| Z-Image Turbo | the model itself; a new setup now gets its own values (before: 30 steps at CFG 4) | 8 | 1 | 1024 |
| FLUX.2 Klein 9B, FIBO 2.0, Ideogram 4.6, MiniMax-H3-Image | as before; only the probes change, to the samples' steps and CFG | | | 768 (Klein 9B), 2048 (H3-Image), 1024 (the others) |

- **`preview_recipe: fizgig`** is what a new setup on the page or in the wizard starts with. **Empty** (*Classic* on the
  page) is how the trainer rendered before 5.32.0.
- **Saved setups do not change.** A configuration, recipe or draft saved before 5.32.0, and a resumed run, has no
  `preview_recipe`, and that means Classic. Other sections of this page give the Classic values.
- **Do not compare likeness scores between the two recipes:** the pictures are made differently.
- Changing **Preview recipe** on the page moves only the values that are still the other recipe's; a value you typed stays.
- In a configuration file the setting decides which files `turbo_lora: auto` and `sample_lora: auto` stand for, the
  sampler, and the negative prompt used while `sample_negative` is empty. Steps, CFG, strengths, the sampling model and
  the sizes are their own settings: the page fills them in, a file you write by hand has to name them.
- Models that are not in the table are not in Fizgig, or render the same under both.

<details><summary>Details per model</summary>

- **MOSS-Image** steps through ComfyUI's *simple* schedule. Without the turbo LoRA: 30 steps at CFG 4 with the
  second-order `res_multistep` sampler, and the pass without the prompt skips layer 22 in the first half of the schedule.
- **MiniMax H3** uses the same schedule and `res_multistep`, for video and sound. The turbo LoRA was made for the full
  model; its time-modulation (AdaLN) layers are converted while sampling, so the pruned model files take them too.
- **SDXL** reads long sample and negative prompts whole, in 77-token pieces (training captions, and the
  prompts of self-training and the reward stage, are still cut at 77). Fizgig tuned these values on Juggernaut XL v9; this
  trainer's default is SDXL Base 1.0.
- **Without a turbo LoRA or sampling model:** Qwen-Image 2.1 25 steps at CFG 3, MiniMax H3 20 at CFG 1, Z-Image Base 25 at
  CFG 4.
- The maths was checked against Fizgig's code on the CPU with small stand-in models. SDXL, MOSS-Image, MiniMax H3,
  Z-Image Base, Anima and Krea 2 also rendered clean samples on the real models (27 December 2026, a rented A100, runs of
  2 steps). Not tested: FLUX 3 Klein on the real model, 16 GB cards, and the same picture side by side with Fizgig's.

</details>

## Sampling with a different model

`sample_model_path` (a `.safetensors` file, a diffusers folder or a repo id) plus `sample_model_quant` use another
checkpoint for sample images only, for example training on Base while previewing on SFT. The current LoRA weights are
copied onto it before each sampling pass, the turbo LoRA (if any) is applied there, and the training model is moved to
system RAM for the duration (so RAM must hold both models; quantize the sampling model if tight).

## Turbo LoRA for samples

Samples and probes render with a turbo (step-distilled) LoRA by default: `turbo_lora: auto` downloads the model
family's own and the sampling defaults are the ones it is made for. It is applied only while generating sample and
probe images, never during training steps. The table gives the Classic values; new setups use Fizgig's where the
[preview recipe](#preview-recipe-fizgig-or-classic-preview_recipe) has them.

Since 4.63.0 a Turbo LoRA file of your own (`turbo_lora`, and `turbo_lora_2` for Wan 2.2 A14B's pair) that is no
longer on disk stops Start and shows in Check settings, naming the setting and the path, instead of failing after the
model has loaded. A Send to vast.ai also uploads `turbo_lora_2` now (before, only the first of the pair went).

| Family | Turbo LoRA | Steps | CFG | Shift |
|---|---|---|---|---|
| MOSS-Image | lodestones' `8-steps-dmd-lora` ([lodestones/Kromoss](https://huggingface.co/lodestones/Kromoss)), Fizgig's pick, distilled from Base | 12 | 1 | 5 |
| Krea 2 | `krea2_turbo_lora_rank_64_bf16` ([Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2)) | 8 | 1 | from the image size |
| FIBO 2.0 | `fibo_2.0_turbo_lora_avg_rank_270_bf16` ([Comfy-Org/Fibo-2.0](https://huggingface.co/Comfy-Org/Fibo-2.0)): Edit Turbo as a LoRA on dev | 4 | 1 | from the image size |
| Qwen-Image 2.1 | `qwen_image_2.1_turbo_lora_avg_rank_178_bf16` ([Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)), extracted from Qwen-Image-2.1-Turbo | 8 | 1 | the Turbo checkpoint's own sigmas |
| Ideogram 4 | `ideogram_4_turbotime_v1` ([ostris/ideogram_4_turbotime_lora](https://huggingface.co/ostris/ideogram_4_turbotime_lora), community, rank 128, 847 MB): few steps, no CFG and no unconditional model. A new setup starts without it (community reports: it wrecks character LoRAs); *Turbo LoRA: the model's own* turns it on | 8 | 1 | logit-normal, mu 0, std 1.75 (ai-toolkit's sampler, its samples') |
| MiniMax H3 | lightx2v's `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16` ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)), the FL2VA Turbo 8-step LoRA | 8 | 1 | 12 |
| Wan 2.2 A14B (text and image to video) | lightx2v's 4-step Lightning LoRAs, rank 64, one per expert ([lightx2v/Wan2.2-Lightning](https://huggingface.co/lightx2v/Wan2.2-Lightning)); the low-noise one is `turbo_lora_2` | 4 | 1 | 5 |
| LTX-2.3 | `ltx-2.3-22b-distilled-lora-384` ([Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)) | 8 | 1 | [its section](#ltx-23-text-to-video-loras-with-sound-since-4260) |
| LTX-2.5 | `ltx-2.5-22b-distilled-lora-450-bf16` ([Lightricks/LTX-2.5-Diffusers](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)) | 8 | 1 | [its section](#ltx-25-since-4260) |
| SDXL | `dmd2_sdxl_4step_lora` ([tianweiy/DMD2](https://huggingface.co/tianweiy/DMD2)), with an LCM sampler | 8 | 1 | none ([its section](#sdxl)) |

FLUX.2 Klein, FLUX 3 Klein, P-H3-Image, MiniMax-H3-Image, PAN 2, Ideogram 4.6, Z-Image, Anima, Ostris MGIT and Wan 2.2
TI2V-5B have none.

FLUX.2 Klein 9B samples on its distilled model, 4 steps at CFG 1 (it had a turbo LoRA before 4.170.3, which broke
every preview: see [its section](#flux2-klein-9b)), P-H3-Image and MiniMax-H3-Image are distilled already (8 and 6
steps, no guidance), PAN 2 samples at 50 steps, CFG 2.5, and FLUX 3 Klein at 50 steps unless the distilled Klein is
the sampling model (see each model's section).

<details><summary>Turbo checkpoints, your own turbo LoRA and a second sampling LoRA</summary>

When the model that renders samples is itself a Turbo checkpoint (training on Krea-2-Turbo or Qwen-Image-2.1-Turbo, a
file name containing "turbo", a Klein name without "base", or a Turbo `sample_model_path`), `auto` adds no turbo LoRA:
the Raw-to-Turbo LoRA on top of a Turbo model would distil it twice, so samples and probes would not show the LoRA as
it is used. A turbo LoRA set by hand on a Turbo model logs a warning.

MOSS-Image renders 12 steps rather than the card's 8 because Fizgig found 12 much better; Fizgig also found that its
turbo LoRA can understate likeness, so judge a run's likeness on full-quality samples (`turbo_lora: ""`, 25 steps, CFG
3.5 since 3.54.0; CFG 2.5 makes good MOSS LoRAs look broken).

The WebUI's *Turbo LoRA* choice (the model's own, none, or a file) moves the steps and CFG between the turbo and the
full-quality defaults while they are still at a default. `turbo_lora` can also be a path to any ComfyUI-format LoRA
with `turbo_lora_strength`. `sample_lora` + `sample_lora_strength` stack a second sampling-only LoRA (for example a
style LoRA) alongside the turbo one.

</details>

<details><summary>The family's own sampling LoRA (sample_lora: auto)</summary>

`sample_lora: auto` (the default) adds the family's own sampling LoRA while samples render its base checkpoint.

- Training MOSS-Image Base (the Base repo, or a single file with "base" in its name, and no separate sampling model)
  that is Kijai's SFT LoRA, `moss_image_sft_lora_blocks_21_to_49_rank_512_bf16`
  ([Kijai/MOSS-image_experimental](https://huggingface.co/Kijai/MOSS-image_experimental), 1.2 GB: SFT minus Base, rank
  512, on blocks 3, 4 and 21-41 with their norms) at strength 1, so previews of a Base LoRA show it with SFT's look;
  Kijai uses the same file at -0.5 on SFT to soften SFT's banding.
- The other models, SFT, and a run with a sampling model get none; `sample_lora: ""` turns it off, a path picks
  another file (WebUI: *Sampling LoRA*, under *Seeds, negative prompt and sampling models*).

</details>

<details><summary>Which LoRA files are applied or refused while sampling</summary>

A run refuses to start when the sampling model or a sampling-only LoRA file names another model family than the one
trained (for example `krea/Krea-2-Turbo`, the Krea 2 wizard's preview model, kept after switching to MOSS-Image), and
a sampling LoRA that matches no layer of the model stops the run with its name. The WebUI clears such leftovers (back
to auto) when the model is switched.

- LoRA layers (`lora_down/up`, `lora_A/B`), `diff_b` bias offsets and `diff` offsets of normalization weights (swapped
  in only while sampling) are applied; Krea 2 LoRAs may use ComfyUI's module names (`blocks.N.attn.wq`) or ours, and a
  FIBO 2.0 LoRA in ComfyUI's fused layout (Comfy-Org's Turbo LoRA) is split back into the model's own, and so is a
  Qwen-Image 2.1 LoRA on ComfyUI's fused feed-forward (`img_mlp.gate_up`, Comfy-Org's Turbo LoRA).
- LoKr (`lokr_w1` / `lokr_w2`, also stored low-rank) and LoHa (`hada_w1_a` ... `hada_w2_b`) are applied too; GLoRA is
  refused with a message, as its change needs the base weights.
- DoRA scales, Tucker LoKr (`lokr_t2`), Tucker LoHa and full-weight diffs of linear layers cannot be applied while
  sampling and are named in a warning. With a turbo LoRA, Krea 2 samples on its distilled schedule (fixed shift, as
  ComfyUI does), and the log warns about guidance other than CFG 1.

</details>

<details><summary>Sample size and how previews decode</summary>

**Sample size.** The WebUI picks the sample size as an aspect ratio (1:1, 4:5, 3:4, 2:3, 9:16 and the landscape ones)
and an area in megapixels (0.25 to 16, 1 MP = 1024 x 1024); it is stored as `sample_width` / `sample_height`,
multiples of 16 (2:3 at 1 MP: 832 x 1248).

Krea 2's previews and probes decode in 512 px VAE tiles: the Qwen-Image VAE normalizes per pixel, so the tiles give
the full decode to 0.06 of an 8-bit level (PSNR 68 dB), at +2.0 GB instead of +7.9 GB per megapixel.

The Flux2 VAE of MOSS-Image and FIBO is not tiled (its GroupNorm and attention see the whole image: tiles would shift
tones by 4-7 levels). Previews and probes of all three decode on a bf16 copy of the fp32 VAE, made for the decode:
0.15-0.25 of an 8-bit level from the fp32 decode (PSNR 53-56 dB), at +1.3 GB instead of +2.0 GB (Krea 2) and +2.55 GB
instead of +3.76 GB (Flux2) at 1 MP, and 25-40% faster. Training latents are still encoded in fp32.

</details>

## Merge LoRAs into the model (`merge_loras`, new in 4.68.0)

Train a new LoRA on top of a model that already has other LoRAs in it (a style LoRA, a body LoRA, a distillation LoRA
of your own) without first making a merged checkpoint.

- **What it does.** Each listed LoRA is added to the model's own weights as the model loads, before it is quantized,
  in list order, each at its own strength. Nothing is written to disk. It is on for training, for samples and for the
  likeness probes, on this PC and on vast.ai alike, for every model family.
- **How to use it.** Train page, Adapter section, "Merge LoRAs before training" (classic UI: LoRA section, "Merge LoRAs
  into the model"): press "Add a LoRA", pick the file, set the strength (-10 to 10, default 1.0), and use the arrows to
  reorder or the cross to remove a row.
  - For Wan 2.2 A14B each row also picks the high-noise expert, the low-noise one or both. In a config file:
    `merge_loras: [{path: style.safetensors, strength: 0.8}, {path: body.safetensors}]` (`expert` is `both`, `high` or
    `low`; the last two only for Wan 2.2 A14B).

<details><summary>What is saved, refused, resumed and sent to vast.ai</summary>

- **What is saved.** Only the new training: the LoRA file does not hold the merged LoRAs, and its metadata names them
  (file name, size, hash, strength). Use the new LoRA in ComfyUI with the same LoRAs loaded first at the same
  strengths.
- **What is refused.** A LoRA that matches no layer of the model (a partial fit only warns; the same rule holds for a
  separate sampling model, `sample_model_path`), OFT, BOFT, GLoRA and combined adapter files (OFT + LoRA, OFT + LoKr,
  LoRA + LoKr, OFT + LoRA + LoKr), and Tucker-decomposed LoKr, LoHa or LoCon files (none of these is a plain added
  weight).
  - A file that is missing or is not a LoRA stops Start, Add to queue and Send before anything loads. The parts of a
    LoRA for the text encoder are not merged.
- **Resume.** Resuming a training state or a fine-tune with a different merge (other files, strengths, experts or
  order) is refused. Files are compared by content, so a file that Send renamed on the instance still matches.
- **vast.ai.** Send uploads the merge files with the run's other model files and points the sent config at them; a
  file that is missing on this PC blocks the send. Remote render (samples drawn on a helper instance) is off while
  LoRAs are merged, because the helper has no copy of them.
- **Limits.** SDXL LoRAs that use the original SDXL layer names (`input_blocks`, `middle_block`, `output_blocks`; most
  SDXL LoRAs made with kohya's sd-scripts) match no layer of the trainer's SDXL model and are refused. A file whose
  metadata does not name its model family is only checked against the model when the model loads, which on vast.ai is
  after the upload.
- **Warnings on the Monitor** (since 4.123.2; before, only the log said so). The Monitor shows a warning when a LoRA
  fits the model only in part, holds text encoder parts that are not merged, has strength 0, is listed twice, or names
  another model family in its metadata. Training goes on. It covers the training model and a separate sampling model
  (not one that a second GPU loads for itself: the log has those). Status key `merge_notice`.

</details>

- **Status.** Never run on real weights yet.

## Dataset page

A dataset's pictures are PNG, JPEG (`.jpg`, `.jpeg`, `.jfif`, `.jpe`), WebP or BMP files, and AVIF (`.avif`, since
4.154.0, as in Fizgig) wherever the installed Pillow reads it (11.3 and later do; the Trainer installs 13 on Python 3.11
and later). `x.jpg` and `x.png` beside each other are two pictures that share the caption `x.txt`.

If they show different things, one of them trains with the wrong caption, so the log, the start warnings and *Check
dataset* name such pictures (three caption files at most). Nothing is said when there is no `x.txt`.

<details><summary>Pictures that share a name: .jfif and .jpe files</summary>

Versions before 5.29.0 did not read `.jfif` and `.jpe`, so many folders hold such a file next to the JPG that was made
from it. A `.jfif` or `.jpe` beside a picture of the same name and another type (`x.jfif` beside `x.jpg` or `x.png`) is
therefore that picture's original.

It does not train, is not shown or counted, and one line in the log names such files. The same goes for control
pictures, the regularisation folder and a folder of likeness references. A copy, a zip or a send takes the file along,
and so do *Set aside* and *Restore*. To train on both, give one its own name.

A `.jfif` or `.jpe` without such a picture beside it trains. In a regularisation folder without a caption, or in an edit
dataset without a control picture, it stops the run, as any picture there does. The start warnings name these files
first, because a folder that worked before may hold some.

</details>

HEIC and HEIF, TIFF, GIF and JPEG XL pictures (and AVIF without the codec) are not read. They are left out, and the log,
the start warnings and the dataset page say how many of each type and name a few (the regularisation folder: the log and
the start warnings).

A file with a readable picture of the same name beside it is not counted: an original next to its converted copy. Save
the others as JPG or PNG to train on them; RulZ Image Preparer does that for HEIC, HEIF, TIFF and AVIF.

Caption dropout (`caption_dropout`, 5% of batches) trains on the trigger word alone rather than the empty prompt
(`caption_dropout_keep_trigger`, on by default, as ai-toolkit does): the trigger by itself then summons the subject,
which is how a character LoRA is usually prompted. Off, a dropped caption is the empty prompt (FIBO: its null
caption), the base model's unconditional input.

<details><summary>Which trigger word is used</summary>

The word is the picture's own: its dataset's trigger, else the run's, and with LoRA Isolation the joined word
(`gweltman`). Isolation's side-by-side pictures keep their caption, because half of each is a stranger. Before 5.29.0
only the run's trigger word was read: a trigger set on a dataset gave the empty prompt (or, beside a run's trigger, no
dropout for that dataset), and Isolation the word before joining. The change was tested on a CPU with small stand-ins;
its effect on a LoRA was not measured.

</details>

Caption embedding noise (`cep_gamma`, since 5.20.0, 0 = off, up to 15) is Conditional Embedding Perturbation: uniform
noise on a training batch's text features, so the model memorises its picture / caption pairs less ("Slight Corruption
in Pre-training Data Makes Better Diffusion Models", NeurIPS 2024).

As in OneTrainer (PR 1235), the value is the noise's standard deviation in percent of each token's own RMS, and 2 is the
suggested start. Samples, probes, region sweeps and the caption cache stay clean, padding gets no noise, and the noise
has a generator of its own, so timesteps and latent noise are the same at any value. It can vary per configuration in a
race. Not yet measured on a real run here.

The tab and button names here are the classic UI's (at `/classic`). In the new UI datasets are on the
**Datasets** page.

The WebUI's Dataset tab lists every dataset as a card with a few thumbnails: the folders in `datasets/` next to the
WebUI (where *Create dataset* makes new ones; git-ignored) and folders elsewhere added with *Add a folder* (remembered
in `datasets/.rulz_datasets.json`; *Remove from list* forgets one without touching its files). Click a dataset to open
it:

![An open dataset: each picture with its Face ref / Body ref / Baseline ticks and its caption](docs/screenshots/07-dataset.png)

<details><summary>Upload, copy, edit and delete</summary>

- *Upload* sends images, video clips and their `.txt` or `.json` captions from the computer the browser runs on to the
  machine running RulZ AI Trainer, a vast.ai instance included; on the same machine that is a plain copy. Files keep
  their names and a file with the same name is replaced; other kinds of files are skipped and listed.
  - Since 3.16.0 files go one at a time in 8 MB pieces: when the connection drops, the piece is sent again after a
    pause and the files already sent stay. The box shows each file and the megabytes sent; keep the page open until it
    says *Uploaded*.
- *Copy from a folder* copies the images and captions of a folder on the machine running RulZ AI Trainer into the
  dataset, sub-folders kept; files the dataset already has are left alone.
- The grid shows every picture with its caption, saved to the `.txt` file as you type, and the *Face ref* / *Body ref*
  ticks; *Train on this dataset* ticks the dataset for training.
- *Delete dataset* (since 4.67.0) deletes an opened dataset that lives in `datasets/`, after a confirmation that shows
  its images, captions and size. On Windows the folder goes to the Recycle Bin; Windows still deletes it for good when
  it is bigger than the Recycle Bin's size limit or on a network drive.
  - Linux, Docker and vast.ai have no Recycle Bin: there it is deleted for good, and the confirmation says so. It is
    refused while a run (going or queued) trains on the dataset. Folders added from elsewhere only have *Remove from
    list*, and Hugging Face zip datasets keep *Forget*.

</details>

<details><summary>Cleaning up a dataset, and ignore areas (new UI)</summary>

**Cleaning up a dataset (new UI).** On a dataset's Pictures tab:
- **Filter the whole dataset**, not only the page shown: *Caption contains* (any case) and *Show* (All, No caption,
  Flagged by Check, Set aside). Both apply together.
- **Set aside** on a picture moves it and its caption to `excluded_by_look/` inside the dataset, which never trains.
  Its `.jfif` or `.jpe` original goes along. Nothing is deleted or overwritten. A caption still being typed is saved
  first; if it cannot be saved, the picture stays. Quick clicks are done one after the other.
- **Undo** (in the message) brings back what was just set aside; **Restore**, under *Show > Set aside*, brings one
  picture back at any time. A name taken meanwhile gets a numbered one (`a_2.png`). Face ref and Body ref ticks are
  removed when a picture is set aside and are not ticked again.
- **Captions** on the Check tab lists, without running anything, captions used on more than one picture, captions that
  are probably too long for the model (an estimate of its tokens) and words in nearly every caption (90% or more of at
  least 10; the trigger word and *woman*, *man*, *person* are left out). *Show N pictures* opens them. There is no
  missing-trigger warning: the Trainer adds the trigger itself.

**Ignore areas (new UI).** *Ignore areas* on a picture opens an editor the size of the window. Paint over what
training should not learn from (a watermark, a hand, another person, a logo); painted parts add nothing to the
training loss and the rest of the picture trains as usual. **The photo file is never changed.** The model still sees a
painted area as context around the rest, so this strongly reduces learning it and **guarantees nothing**.
- *Brush* and *Eraser* with a size slider, *Undo*, *Clear* and *Save* (Ctrl+S). Closing with unsaved paint asks first.
- Mouse, pen and touch paint. From the keyboard, with the painting area focused: arrow keys move the brush, Space or
  Enter paints a dot, Shift with an arrow paints a line; B and E pick the tool, `[` and `]` the size.
- The card shows the share, such as *12% ignored*. **Above 75% the editor warns**: the rest of that photo then trains
  several times harder in each spot, since every picture counts the same. A photo painted over completely is left
  out of the run.
- The areas follow the picture through face and bust crops, mirroring, every training size and `background_kept`, on one
  GPU, several and a parallel race. They go along with *Set aside* and *Restore*, *Copy from a folder* and a send to
  vast.ai; an upload takes a `<picture name>.mask` file picked with the picture.

  An instance whose Trainer is too old to know them would train the painted parts too, so a send, a queued run and a
  split race **do not start there**: update it first (the Send dialog offers it and warns beforehand). A queued run goes
  on to the next instance.
- Each mask is `ignore_masks/<picture name with its ending>.mask` in the dataset folder (a 1-bit PNG, black is
  ignored). A photo replaced after painting has its mask left unused, and its card says so.
  Paint never lands on a photo that was replaced while the editor was open: the save is refused.
- **Masked photos are left out of the identity loss, the element boost and the Isolation pairs**; the run's log says
  so. The region watch and the region sweeps (training and held-out photos) read the unpainted part alone. Videos,
  edit pairs (FIBO 2.0) and regularisation pictures do not use masks, and the log says that too. Likeness references
  still read the whole photo.
- *Not tried yet on a real GPU or a rented instance: tested with small runs on the CPU.*

</details>

<details><summary>Look consistency filter (faces)</summary>

**Look consistency filter** (after Fizgig's), in the opened dataset: finds the pictures whose face drifts from the
look you want.
- **Baselines.** Tick *Baseline* on a few pictures that nail the look; 3 is a good number, since one photo would bake
  its own angle and light into every score.
- **Scan.** Every picture's largest face is embedded with the face model the likeness probes use (InsightFace ArcFace)
  and scored by its mean cosine similarity to the baselines' faces, worst first.
  - 0.45 and up is a solid match.
  - 0.30 to 0.45 is the same person, drifting.
  - Under 0.30 is likely off-look or someone else.
  - Pictures without a face get no score; judge those by eye.
- **Auto-suggest** marks the pictures under the fence: the median minus 1.5 times the interquartile range of the
  scores, never under 0.25, and only with at least 4 faces. Baselines and faceless pictures are never marked.
- **Move marked out** moves the marked pictures and their captions into `excluded_by_look/` inside the dataset,
  keeping sub-folders. That folder never trains and nothing is deleted. *Move all back* restores them.
- The scan is saved with the dataset as `look_scores.json`. Each picture in the grid shows its look score.

</details>

<details><summary>Body outliers, and a measured example</summary>

**Body outliers.** The *Body outliers* switch above the buttons runs the same filter on the body. It has its own
baselines (tick pictures that show the body you want), scan, marks and file (`look_scores_body.json`).

- The score is the cosine similarity of the picture's body window (the trainer's body score: neck to mid-thigh, turned
  upright, the person cut out on grey, embedded with DINOv2) to the baselines' windows, so a different build, skin,
  hair or outfit shows, and so does an unusual pose or a rear view when the baselines are all front views.
- DINOv2 cosines sit high and close together, so there are no ArcFace-style 0.45 / 0.30 rules: the colours read off
  the scan's median and fence, and the fence has no floor.
- A picture without shoulders and hips in the frame, or with under 60% of its window inside it (a portrait), gets no
  score. It runs on the *SAM 3 / NLF device* (Identity similarity) and downloads the pose model and DINOv2 once, as the
  trainer does. On one 60-photo set, 22 had a usable window; with three front views as baselines the fence flagged a
  pose lying on sand and two rear views. *Warm up look outliers* eases in the outliers of both scans.

On a real 60-photo set with three front-facing baselines, the scan took about a minute on the CPU. The median match
was 0.60 and the fence 0.36. It flagged an extreme close-up with the eyes cropped off and a small, distant face turned
away: real shots, just unusual.

</details>

<details><summary>Check dataset</summary>

**Check dataset** (since 4.18.0), in the opened dataset: finds what is known to hurt a character LoRA before you
train. It runs on the CPU (no GPU), reads every picture once and reports in plain sentences; it changes nothing by
itself.
- **Near-identical photos.** SSCD, the copy detector of the trainer's copy check, compares every pair. Pairs above the
  copy limit (0.50, or the set's own typical best match plus 0.10 when the whole set already looks alike) are joined
  into groups, so three shots of one pose are one group.
  - Each group shows its thumbnails with a *Keep* choice; *Move the others out* puts the rest and their captions into
    `excluded_by_look/` (never trained; *Move all back*, in the Look consistency filter above, restores them).
- **Faces.** InsightFace (the likeness probes' detector) lists the photos with no face, with several faces of similar
  size, with a face under 48 px, or with the face cut off by the frame, the largest face's size as a share of the
  picture, and the spread of head poses. The pose is a rough guess from the five face keypoints: frontal up to 20
  degrees of turn, profile from 60, three-quarter between.
- **Framing.** Headshot, waist-up and full body per photo, by the prompt check's rules (face height share, the space
  below the chin, hips in the frame from the pose model), so a set of close-ups is not asked for full-body probes.
  Since 4.73.0 a close chest-up photo counts as waist-up, not headshot, so a set with few true headshots says so: its
  headshot probes tend to drift to chest-up.
- **Resolution.** The photos that would be upscaled by more than 1.25x in area at the largest of the Train tab's
  *Training resolutions* (1 MP when none is picked), and how many aspect buckets the set makes.
- **Shared captions.** Pictures with the same name and different endings (`a.jpg` and `a.png`), which train on one
  caption file.
- **Warnings** come first: for example "38 of 40 photos are frontal: add three-quarter and profile views", or "Only 1
  of 20 photos shows the full body". The thresholds are starting values (named constants in
  `rulztrainer/datacheck.py`). When the report is current, its first warning is also listed with the start warnings of
  the Train tab and the wizard ("Dataset check: ... (see the Dataset page)"); starting never runs the check. Shared
  captions are left out of that line, because the start warnings look for them themselves.
- **Where it lives.** Inside the dataset, in `.rulz_cache/`: `sscd.npz` (descriptors), `datacheck_items.json` (faces
  and poses) and `check.json` (the last report). They are keyed by each picture's path, time and size, so the next
  Check only reads pictures that changed, and a report is shown as out of date once a picture is added, removed or
  changed.
- **Speed.** On this PC's CPU, 20 photos of about 3000-3800 x 4000-5100 px took 31 s the first time and 5 s again; 62
  photos of 784 x 1168 took 31 s and 5 s again (most of the first run is loading the three models). On the 20-photo
  set the check found the two known near-duplicate pairs (0.72 and 0.53) and a third pair from one kitchen shoot
  (0.69).

</details>

<details><summary>Warm up look outliers</summary>

**Warm up look outliers** (`look_warmup`, Train tab, Per-image loss watch section; off by default) is for such shots
when you keep them.

The pictures under the scan's fence start at a loss weight of `look_warmup_start` (0.4) and reach full weight after
`look_warmup_epochs` (4) epochs of their dataset, while the identity forms from the typical pictures. It needs a scan
of the dataset (Fizgig's `fizgig_look_scores.json` is read too), works without the loss watch, and a race
configuration may switch it.

</details>

**Several datasets per run.** On the Train tab (Dataset section) tick the datasets a run trains on. Each can train at
its own resolutions (none picked: the run's *Training resolutions*) and has *Repeats*, how many times each of its
images comes up per epoch (default 1): a dataset at 2 counts twice as much as one at 1, which weights a small or
important set up. In YAML:

```yaml
datasets:
  - {path: datasets/anna_portraits}
  - {path: datasets/anna_full_body, resolutions: [0.5, 1.0], repeats: 2}
```

<details><summary>Resolutions and caches with several datasets</summary>

The run trains at every resolution any dataset uses (resolution step-up steps through all of them; a dataset joins the
stages at its own resolutions). Each dataset caches its latents and region maps in its own `.rulz_cache`, so it trains
again without re-encoding whatever it is combined with; text embeddings, the face analysis and loss-watch exclusions
live in the first dataset's cache (or `cache_dir`, which then holds everything).

A config with a single `dataset_dir` and no `datasets` trains that folder as before; listing a dataset twice, or one
inside another (whose scan includes its sub-folders), is refused.

</details>

A dataset can also carry a **loss weight** (`weight`, above 0, default 1; *Loss weight* on the dataset row) and a
**per-epoch sample count** (`samples`, 0 or more, default 0; *Per epoch*):

```yaml
datasets:
  - {path: datasets/anna_portraits, weight: 1.0}
  - {path: datasets/street_photos, weight: 0.4, samples: 30}
```

<details><summary>How the loss weight and the sample count work</summary>

`weight` multiplies the training loss of every picture of that dataset (its crops too), the way `reg_weight` does for
the regularisation set: 0.4 makes that dataset pull the LoRA 0.4 times as hard per step as a dataset at 1, without
changing how often its pictures come up (LoRA Isolation's side-by-side pairs of the dataset scale with it too). It
works in a `race_parallel` race as in any other.

- `samples` caps how many items of the dataset an epoch trains on, after repeats: 0 trains every image times its
  repeats as before, N trains at most N, a fresh draw each epoch from the run's seed (a resumed run draws a new subset
  from that point: the draw's state is not saved).
- With the per-image sampling weights (the curriculum, the loss watch) the weights act inside the capped share, so the
  count stays N. Each size bucket gives a fixed share of the N, so every epoch has the same number of items and steps,
  and the epoch the loss watch, the curriculum and the regularisation quota count is the capped one.
- A cap at or above the dataset's size changes nothing. The log has one line per dataset whose weight or count is not
  the default. Configs written before these two keys load unchanged.

</details>

## FIBO 2.0 (Bria): training on dev, using the LoRA on Edit Turbo

RulZ AI Trainer also trains LoRAs for [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev), Bria's 8B
single-stream DiT (44 blocks, Qwen3-VL-4B text encoder, the same Flux2 VAE as MOSS-Image).

Pick **FIBO-2.0-dev** as the model, or any diffusers folder / repo id whose transformer is a
`BriaFibo2Transformer2DModel` (the architecture is detected from the model; `model_arch: auto`). The repo is gated:
accept its terms on Hugging Face and `hf auth login`.

- **Train on dev, use on Edit Turbo.** [Fibo-2.0-edit-turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) is
  distilled from dev with a byte-identical transformer config, so a LoRA trained on dev loads onto it unchanged. Bria
  says Turbo itself is not meant for fine-tuning.
- **Use the LoRA in diffusers.** These files are not expected to load in ComfyUI; the box on the output format has the
  code.
- **Not yet:** the `text_render` text images. Single files and the turbo LoRA for previews come from Comfy-Org (see
  [Model sources](#model-sources-and-quantization) and [Turbo LoRA for samples](#turbo-lora-for-samples)).

<details><summary>Captions, LoRA targets and timesteps</summary>

- **Captions** are plain `.txt` sentences or structured VGL `.json` captions next to each image (the `.json` wins). A
  JSON caption is cleaned the way the model was trained (empty values and score keys dropped, compact form), and the
  trigger word goes into its `short_description`.
  - Caption dropout trains on FIBO's null caption with the trigger in its `short_description`
    (`caption_dropout_keep_trigger`), or on the null caption itself.
- **LoRA targets.** The six usual groups map onto FIBO's `to_q/k/v`, `to_out`, `w1/w3` and `w2`; FIBO adds
  `cross_attn` (the five text-injection blocks), `adaln`, `refiner`, `perceiver` and `embed`. Bria's own trainer
  adapts every Linear layer (all of these); the default here is the six block groups.
- **Timesteps.** `timestep_sampling: reference` uses Bria's recipe (sigma ~ sigmoid(N(shift, 1)) with the shift set by
  the image size, 10% uniform); the other modes work as for MOSS. Previews use the pipeline's schedule (size-shifted
  sigmas, CFG as a second pass with the null caption); Bria samples dev at 50 steps / CFG 5, 20-30 steps is fine for
  previews. The MOSS-only sample shift and skip layer are ignored.

</details>

<details><summary>Memory and speed on a 16 GB card</summary>

- **Memory.** The bf16 transformer is 16 GB, so `transformer_quant: auto` quantizes it to int8 (W8A8) on GPUs under 22
  GB; set `none` for bf16 on a larger card. The text encoder (8.9 GB bf16) is loaded for caching only and unloaded
  afterwards (`text_encoder_quant: int8` halves it). Measured on a 16 GB RTX 4060 Ti with int8 + W8A8, rank 16 on the
  six block groups, gradient checkpointing, batch 1:

  | Resolution | Peak training memory | Step |
  |---|---|---|
  | 512 px | 8.9 GB | 2.6 s |
  | 768 px | 9.7 GB | 5.7 s |
  | 1024 px (1 MP) | 11.0 GB | 10.9 s |

  Loading and quantizing the transformer takes about 30 s; a 512 px preview of 12 steps with CFG takes about 10 s.

</details>

<details><summary>Output format, and loading the LoRA in diffusers</summary>

- **Output format.** FIBO LoRAs are saved in the diffusers / PEFT format (`transformer.<module>.lora_A/B.weight` with
  Bria's module names, plus the adapter config in the file metadata, alpha / rank folded into `lora_B` as for Krea 2).
  - ComfyUI runs FIBO 2.0 from Comfy-Org's single files, but in its own fused layout (`attention.qkv`,
    `feed_forward.w13`), and its LoRA loader has no map from Bria's names onto it, so these files are not expected to
    load there (not tried; nothing in RulZ AI Trainer writes ComfyUI's FIBO layout).
  - Use the LoRA in diffusers:

  ```python
  import torch
  from diffusers import BriaFibo2Pipeline  # diffusers main (PR #14991)
  pipe = BriaFibo2Pipeline.from_pretrained("briaai/Fibo-2.0-edit-turbo", dtype=torch.bfloat16).to("cuda")
  pipe.transformer.load_lora_adapter("output/<job>", weight_name="<job>.safetensors")  # the pipeline has no load_lora_weights
  edited = pipe(prompt=vgl(scene), image=source, num_inference_steps=4, guidance_scale=1.0).images[0]
  ```

**Loading the LoRA in diffusers.** `BriaFibo2Pipeline` has no `load_lora_weights`; load through the transformer as
above. On a 16 GB card the bf16 transformer needs offloading (`pipe.enable_sequential_cpu_offload()`): load the LoRA
*before* enabling it.

Loaded afterwards, the adapter weights miss the offload hooks and the output is noise or black (diffusers'
pipeline-level loader works around this; the transformer-level one does not).

</details>

<details><summary>Verified: likeness on 12 photos of one person</summary>

**Verified** (12 photos of one person, 512 px, rank 16, lr 2e-4, `reference` timesteps, int8, one RTX 4060 Ti):

| | Face likeness (ArcFace vs 3 reference photos) |
|---|---|
| Probes during training, steps 0 / 50 / 100 / 150 / 200 / 250 | 13.5 / 36 / 46 / 58 / 58 / 61 % |
| diffusers `BriaFibo2Pipeline` on **dev**, text-to-image, base vs LoRA | 15 % vs **65 %** |
| diffusers on **Edit Turbo**, re-pose edit of another person's photo, base vs LoRA | 12 % vs 22 % |
| diffusers on **Edit Turbo**, "make the person smile" edit, base vs LoRA | 9 % vs 14 % |

The LoRA file loads into diffusers' transformer without warnings, and with the same LoRA the diffusers model and RulZ
AI Trainer's produce bit-identical outputs.

Note what an edit does, though: Edit Turbo conditions on the source image, so a text-to-image LoRA shifts an edit
toward the trained identity only partly; it does not replace the face in a photo of someone else.

Replacing identities in edits needs edit-pair training (see [Edit training (since 4.22.0)](#edit-training-since-4220)
below). Generation with the LoRA (dev, or Turbo given no source image) carries the full identity.

</details>

### Edit training (since 4.22.0)

FIBO 2.0 can train edit LoRAs from before / after picture pairs:

- **Folder layout.** Put each target picture (the result after the edit) in the dataset folder (`dataset/photo.png`),
  its matching control picture (the picture before the edit) in a control subfolder with the same relative path and
  file stem (`dataset/control/photo.png`, any supported image extension), and the edit instruction in
  `dataset/photo.txt` (a `.json` caption with `edit_instruction` also works).
- **Enabling it.** On the Train tab, set **Control folder (edit pairs)** on the dataset row (usually `control`, or
  another relative subfolder; config key `control_dir` in the dataset entry). Absolute paths and paths outside the
  dataset are refused. Leave it empty for normal text-to-image training, where pictures in `control/` also train as
  ordinary pictures.
- **Status and check run.** Not yet tested on the real model. Queue the `fibo2_edit` case with
  `python -m rulztrainer.checkrun queue --config base.yaml --only fibo2_edit --tag <tag>`. After it trains, run
  `python -m rulztrainer.checkrun edit-check <tag>` on the machine holding the job to compare right and shuffled
  controls.
- **Using the LoRA.** Load it in diffusers' `BriaFibo2Pipeline` on `Fibo-2.0-dev` or `Fibo-2.0-edit-turbo`, and pass
  the control picture as the image to edit (`image=source`), as in the example above. FIBO LoRAs do not load in
  ComfyUI.

<details><summary>Pairing, conditioning, samples and probes</summary>

- **Pairing and aspect ratio.** Each training picture pairs with exactly one control picture by relative path and file
  stem; missing or duplicate matches stop the run before training starts. The control picture is center-cropped to the
  training picture's bucket size, so pairs should share the same aspect ratio.
- **Conditioning.** The edit instruction is encoded together with the control picture, as ComfyUI's
  **TextEncodeFibo2** does with one image. A plain `.txt` instruction gets the trigger word in front, as any caption
  does. A `.json` caption's `edit_instruction` is kept as written, with the trigger word before the instruction.
- **Samples and probes.** Likeness probes are off during edit training. Sample previews also render the first 3 edit
  pairs using their control pictures and instructions, named `edit_<stem>_step<step>_<n>.png`; the Monitor shows them
  as numbered prompts.

</details>

<details><summary>What edit runs refuse</summary>

- **Refused in this version.** Edit runs refuse races, full fine-tune, identity loss, region-weighted loss, region
  sweeps and held-out images, training maps, LoRA Isolation, video, trigger-word attention localizing
  (`attn_localize`), reward steps, self-training, resolution step-up, and sample or probe rendering on a second GPU
  (`sample_async` / `probe_async`).
  - Remote render and parallel jobs on data-parallel runs are switched off with a log line.

</details>

## Krea 2: training on Raw, using the LoRA on Turbo

RulZ AI Trainer trains LoRAs for [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw), Krea's 12B single-stream
DiT (28 blocks with grouped-query attention, a Qwen3-VL-4B text encoder whose twelve tapped layers are fused per
token, and the 16-channel Qwen-Image VAE).

Pick **Krea-2-Raw** as the model, or any diffusers folder / repo id whose transformer is a `Krea2Transformer2DModel`
(detected from the model). The repo is gated: accept the Krea 2 Community License on Hugging Face and `hf auth login`.
The download skips the repo's 26 GB single-file copy and sample images (about 35 GB).

- **Train on Raw, use on Turbo.** Krea publishes Raw as the checkpoint to train on and uses LoRAs trained on it with
  [Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo), the 8-step distill (its own
  [Krea-2 LoRAs](https://huggingface.co/collections/krea/krea-2-loras) work that way).
  - Set `sample_model_path: krea/Krea-2-Turbo` with `sample_steps: 8` and `sample_cfg: 1` to preview (and probe) the
    LoRA as it will be used; Turbo is gated separately, so accept its license too. Sampling Raw needs 28-52 steps with
    guidance.

<details><summary>Memory and quantization</summary>

- **Memory.** The transformer is 25 GB in bf16, 13.5 GB in int8, about 8 GB in nvfp4. `transformer_quant: auto` counts
  the memory the model will live in, all GPUs of a model split together: bf16 from 40 GB, int8 (W8A8) from 22 GB, else
  nvfp4.
  - One 16 GB card therefore trains in nvfp4 (int8 plus the VAE already fill 14.2 GB, with no room left for training
    activations at 1 MP); two 16 GB cards with `multi_gpu: model_split` train in int8, the model loaded on the CPU and
    its blocks placed directly on both cards.
  - On an RTX 50 card nvfp4 runs on the FP4 tensor cores (see
    [nvfp4 compute](#nvfp4-compute-native-fp4-on-blackwell-nvfp4_matmul)): 9.2 s per step at 1 MP on an RTX 5060 Ti,
    peaking at 14 GB.
  - Split in int8 over an RTX 5060 Ti + RTX 4060 Ti: 10.0 s per step at 1 MP, peaking at 11.5 / 10.5 GB, with int8's
    smaller error (weights only, under 1%).

</details>

<details><summary>Guidance, single files, text features, latents and timesteps</summary>

- **Guidance.** `sample_cfg` uses the same convention for every model (1 = off). Krea's `guidance_scale` g is
  `sample_cfg` g + 1 here: Krea's 4.5 for Raw (its pipeline's default, 28 steps) is 5.5.
- **Single files.** `model_source: files` loads ComfyUI's Krea 2 files (diffusion model, Qwen3-VL-4B text encoder,
  Qwen-Image VAE), including finetunes and the gated Turbo, without the Hugging Face repo; see
  [Model sources](#model-sources-and-quantization).
- **Text features** follow `Krea2Pipeline`: the prompt in Krea's system/user template, twelve Qwen3-VL hidden layers
  per token. The pipeline pads every prompt to 512 tokens; padding is never attended to and text tokens have no
  position in the DiT, so the cache stores only the real tokens (a few MB per caption) with the same result.
- **Latents** come from the Qwen-Image VAE (16 channels, 8x), normalized with its per-channel mean/std and packed 2x2
  into 64 channels, so they are cached under their own file names (`_qwenvae`); region maps are shared with the other
  models (16-pixel cells either way).
- **Timesteps**: `timestep_sampling: reference` is a logit-normal shifted like the sampler (Krea has not published its
  training distribution); the default `logit_normal` works as for the other models.

</details>

<details><summary>LoRA targets</summary>

- **LoRA targets**: the usual groups map onto `attn.to_q/k/v`, `attn.to_out.0`, `ff.gate/up`, `ff.down`; Krea 2 adds
  `attn_gate` (the sigmoid output gate of every attention), `text_fusion`, `text_in` and `embed`. Krea's own LoRAs
  adapt all of them (rank 32).
  - **By default Krea 2 trains the usual groups plus `attn_gate` and `text_fusion`** (`lora_targets: []` means the
    family's default; a config that lists its targets keeps them). The text-fusion stack (2 layerwise + 2 refiner
    blocks mixing the 12 text-encoder layers) is under-trained by the attention + feed-forward recipe: in
    [Fizgig](https://github.com/shootthesound/Fizgig)'s tests, scaling a finished LoRA's text-fusion blocks x3 lifted
    likeness 2-7 points on every LoRA but an overtrained one.
  - At rank 16 this adds 8.9M LoRA weights (48.2M -> 57.1M). The text-fusion blocks are checkpointed like the main
    ones, and since their gradient flows back through every block, `lora_blocks` no longer skips the backward of the
    earlier blocks while they are trained.
  - ComfyUI loads these keys (`transformer.text_fusion.*` and `attn.to_gate` map to its `txtfusion.*` / `attn.gate`).
  - `text_in` (off by default) is the text projection alone: the two layers that bring the fused text features into the
    main blocks. Before, it trained only together with the image and timestep projections and the final layer, as part
    of `embed`, which still includes it.
    - After diffusion-pipe, whose Krea 2 LoRAs train the text fusion and this projection besides the blocks. Its author
      says that helps on just about any dataset, without numbers; it has not been measured here. Race the default
      layers against the default with `text_in` to find out.
    - It is saved as `transformer.txt_in.linear_1` / `linear_2`, the same names as under `embed`; ComfyUI maps them to
      its `txtmlp.1` / `txtmlp.3`.

</details>

<details><summary>Export format, and using the LoRA in diffusers</summary>

- **Export** is the diffusers / PEFT format with the same module names as Krea's LoRAs
  (`transformer.transformer_blocks.<n>.attn.to_q.lora_A.weight`).
  - Alpha / rank is folded into `lora_B` and the adapter config in the metadata says alpha = rank, so every loader
    applies the strength the samples showed: ComfyUI reads no alpha from the metadata, and before 3.18.0 a LoRA with
    alpha unlike its rank (rank 32, alpha 16) acted at rank / alpha times that strength there.
  - The trained alphas are kept in the metadata for resuming.

```python
from diffusers import Krea2Pipeline  # needs peft for load_lora_weights
pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe("<trigger>, ...", num_inference_steps=8, guidance_scale=0.0).images[0]
```

</details>

<details><summary>What was checked against diffusers</summary>

Verified against diffusers: `tests/test_krea2.py` checks the port against `Krea2Transformer2DModel` (tiny random
weights; also the compact text layout, the latent packing, the schedule against `FlowMatchEulerDiscreteScheduler`, and
an exported LoRA merged into diffusers' weights).

With the real Raw weights in bf16 the port matches diffusers' model to bf16 rounding (cosine 0.99999 over a 512x512
prediction), and the compact prompt features are as close to the pipeline's (cosine 0.99989) as the pipeline is to
itself at another padding length.

</details>

## Qwen-Image 2.1

RulZ AI Trainer trains text-to-image LoRAs for [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1),
Qwen's 7B single-stream DiT (32 blocks, one modulation shared by every block, a Qwen3-VL-8B text encoder read at its
last layer before the final norm, and its own RGBA VAE: 16x, 64 channels). Pick **Qwen-Image-2.1** as the model. Edit
LoRAs (before / after pairs with reference images) are not supported yet.

- **Files.** By default the model comes as Comfy-Org's single files
  ([Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), int8 ConvRot): the diffusion model
  (7.3 GB), the Qwen3-VL-8B text encoder (9.4 GB, used to cache the captions and then unloaded) and the VAE, so one 16
  GB card trains it.
  - The diffusers repo (`model_source: hf`) works too; `transformer_quant: auto` makes a bf16 model int8 from 11 GB
    and keeps bf16 from 24 GB. A file name containing "turbo" marks Qwen-Image-2.1-Turbo.
- **Recipe** (Fizgig's, which the setup wizard suggests): 0.5 MP (it keeps more of the model's sharpness than 1 MP and
  is quicker), rank 8 at learning rate 2e-4 (rank 16 at half the rate for big or mixed datasets; 1.5e-4 for styles),
  EMA 0.98.
  - For a style the wizard itself now suggests rank 16 with CAME at 5e-5 (CAME has not run on a real model in RulZ AI
    Trainer yet). Fizgig found identity sits in blocks 10-14 (`lora_blocks: 10-14` trains only those).
- **Licence**: the Qwen Research License, non-commercial use unless Qwen grants more; a shared LoRA or fine-tune must
  say "Built with Qwen" or "Improved using Qwen".

<details><summary>The training adapter</summary>

- **Training adapter** (`training_adapter: auto`, the default). [Fizgig](https://github.com/shootthesound/Fizgig)
  measured that Qwen-Image 2.1 LoRAs trained alone collapse into texture or wobble part-way, with nothing in the loss
  to warn you; trained with a frozen *training adapter* (a small LoRA that is on for every training step, off for
  samples and probes, and never saved into your file) likeness reached 77 against 56 without.
  - `auto` downloads Fizgig's
    ([ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter),
    80 MB); `""` trains without one, a path uses another, `training_adapter_strength` scales it.
  - MiniMax H3, P-H3-Image, MiniMax-H3-Image, Ideogram 4.6 and Z-Image Turbo have their own too (see their sections).
    The other families have none; a path works on them too, except on SDXL and Ostris MGIT.
  - Since 4.88.0 a full fine-tune of Qwen-Image 2.1 keeps it on too, as Fizgig's trainer does (frozen while the
    weights train, never in the saved changes or the extracted LoRA; not measured on a fine-tune: the fine-tune
    results below were made without it).
  - Ideogram 4.6, MiniMax H3 (since 4.89.0), MiniMax-H3-Image and P-H3-Image (since 4.92.0) and Z-Image Turbo
    fine-tunes keep theirs as well.

</details>

<details><summary>Buckets, attention, text features and samples</summary>

- **Buckets** are multiples of 32 px (the model takes its image tokens in 2x2 groups); latents are cached under their
  own names (`_qi21vae`), region maps are shared with the other models.
- **Attention** is block-causal as in the reference: caption tokens see only the caption before them, image tokens see
  everything, and the caption tokens are modulated at t = 0. RoPE positions are counted per sample, so a padded batch
  predicts exactly what each sample predicts alone.
- **Text features** follow `QwenImage21Pipeline`: the prompt in Qwen's system/user template, the last decoder layer's
  output before the final RMSNorm (hooked out, as the pipeline does on transformers 5), the system turn dropped. The
  int8 text encoder runs weight-only: W8A8 moved the features 5-8% against it at the same speed.
- **Samples** render with Comfy-Org's Turbo LoRA (8 steps, CFG 1, the Turbo checkpoint's own sigmas). Without it they
  follow the pipeline: the dynamic exponential shift (0.5 at 256 tokens to 0.9 at 8192) with the terminal stretch to
  0.02, 25 steps (ComfyUI's template) at CFG 1: Qwen-Image 2.1 is meant to be sampled without guidance.
  - Sample sizes are rounded down to multiples of 32. Previews decode in 512 px VAE tiles: this VAE normalizes per
    pixel, so they give the full decode to 0.3 of an 8-bit level (PSNR 54 dB) at +1.7 GB instead of +6.6 GB at 1 MP.

</details>

<details><summary>LoRA targets, export, and using the LoRA in diffusers</summary>

- **LoRA targets**: the usual groups map onto `attn.to_q/k/v`, `attn.to_out.0`, `img_mlp.gate_layer/proj`
  (ffn_up_gate) and `img_mlp.out` (ffn_down); `text_in` adds the text projection and `embed` the image / timestep
  projections, the shared modulation and the final layer.
- **Export** is the diffusers / PEFT format (`transformer.transformer_blocks.<n>.attn.to_q.lora_A.weight`). ComfyUI's
  LoRA loader maps these keys, `img_mlp.gate_layer` / `img_mlp.proj` onto the two halves of its fused `gate_up`. Alpha
  / rank is folded into `lora_B` (as for Krea 2), so any alpha loads at the trained strength.

```python
from diffusers import QwenImage21Pipeline  # needs peft for load_lora_weights
pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe("<trigger>, ...").images[0]
```

</details>

<details><summary>Measured speed, and what was checked against diffusers</summary>

- **Measured** on an RTX 5060 Ti (16 GB), int8, 0.5 MP, rank 8, identity preset: about 2.5 s per step with
  torch.compile, 10 of 32 blocks keeping their activations at a 13.1 GB peak.

Verified against diffusers: `tests/test_qwen21.py` checks the port against `QwenImage21Transformer2DModel` (tiny
random weights, a padded batch against each sample alone), ComfyUI's fused single-file layout, the schedules against
`FlowMatchEulerDiscreteScheduler`, an exported LoRA merged into diffusers' weights, the Turbo LoRA's fused
feed-forward split onto both halves, and the training adapter (on while training, off while sampling, not saved).

</details>

## FLUX.2 Klein 9B

RulZ AI Trainer trains text-to-image LoRAs for Black Forest Labs' FLUX.2 Klein 9B
([black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)): 9B weights,
8 double and 24 single blocks, the Qwen3-8B text encoder and the Flux2 VAE of MOSS-Image / FIBO 2.0 / FLUX 3 Klein.

Pick **FLUX-2-Klein-9B-Base** as the model; **FLUX-2-Klein-9B** is the 4-step distilled model, for samples. Its keys
are the same as Base's, so it is told apart by its name: the trainer warns on a file named as distilled, and a renamed
Base file should keep "base" in its name.

Training image editing is out of scope: a LoRA trained here still loads for editing. FLUX.2 dev is not supported and
is refused on load; Klein 4B is its own model entry ([below](#flux2-klein-4b)), and each entry refuses the other
size's files by name.

- **Gated repos.** BFL's repos are gated with automatic approval: accept the FLUX Non-Commercial License on
  [FLUX.2-klein-base-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8) (and on
  [FLUX.2-klein-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) for distilled samples) and log
  in with `hf auth login`.
  - The default `files` source takes BFL's fp8 file with
    [Comfy-Org/Flux-2-Klein-9B](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B)'s text encoder and VAE (not gated).
  - The `hf` source reads BFL's root `flux-2-klein-base-9b.safetensors`, `text_encoder/`, `tokenizer/` and `vae/`,
    about 32 GB; a diffusers `transformer/` folder also loads.

**Not run yet:** a full training run on real Klein weights, and a trained LoRA in ComfyUI.

<details><summary>Memory and text features</summary>

- **Memory.** No int8 release exists: the fp8 file is read up to bf16 (Fizgig's fp8-resident mode is not ported) and
  `transformer_quant: auto` quantizes it: nvfp4 below 18 GB, int8 from 18 GB, bf16 from 30 GB, counting all GPUs of a
  model split. These thresholds come from Fizgig's measurements on its own code (a rank-32 LoRA: int8 17.1 GB, 4-bit
  9.9 GB at 1 MP), not from runs of this port.
  - `text_encoder_quant: auto` keeps Qwen3-8B in bf16 from 19.5 GB, else int8 ConvRot.
- **Text features.** Layers 9, 18 and 27 of Qwen3-8B, right-padded to 512 tokens with thinking off in the chat
  template, as ComfyUI, diffusers and ai-toolkit do. Fizgig also runs these layers through Qwen3's final RMSNorm;
  ComfyUI does not, so this port does not. Each cached caption takes about 12.6 MB (the padding rows are part of the
  recipe).

</details>

<details><summary>Training, blocks and the LoRA file</summary>

- **Training.** `timestep_sampling: reference` is Fizgig's flux2_shift. The default targets are the Linears of all 32
  blocks, as ai-toolkit and Fizgig train. Fizgig's 1 / 1000 timestep offset is a leftover of its old trainer that
  sampling does not share, so it is left out here.
- **Blocks.** `model.layers` runs double then single: blocks 0-7 are `double_blocks`, 8-31 are `single_blocks`, for
  `lora_blocks`, block swap, the model split and attention localization.
- **LoRAs** are saved under BFL's module names (`diffusion_model.<module>.lora_A / lora_B`, alpha folded in), the
  layout ai-toolkit writes, for ComfyUI's Load LoRA node and diffusers' `Flux2KleinPipeline.load_lora_weights`.

</details>

<details><summary>Samples, and why the distill LoRA is no longer used</summary>

- **Samples.** As in Fizgig, picking the model sets the distilled `black-forest-labs/FLUX.2-klein-9b-fp8` as
  `sample_model_path` (about 9 GB, gated, downloaded at the start of the run): 4 steps at CFG 1 on ComfyUI's simple
  schedule at shift 2.02.
  - Cleared, Base samples 40 steps at CFG 4.5 with Fizgig's negative prompt on BFL's empirical-mu schedule; a full
    fine-tune always does.
  - Before 4.170.3 `turbo_lora: auto` took vafipas663's
    [flux2-klein-base-9b-distill-lora](https://huggingface.co/vafipas663/flux2-klein-base-9b-distill-lora) at strength
    1, whose author reports static noise above 0.5.
  - On the real Base it turned every sample and probe into a field of scraps from step 0, with nothing for the
    likeness scores to find; the same prompts and seeds without it were clean. A setup saved before then keeps its 4
    steps at CFG 1: set the distilled model, or 40 steps at CFG 4.5.
  - A turbo LoRA file of your own in `turbo_lora` is sampled on that schedule too; lower strengths of vafipas663's are
    untested here.

</details>

<details><summary>What was checked</summary>

What is tested without weights (`tests/test_flux2.py`): the port against diffusers' `Flux2Transformer2DModel` with
random weights, the key layouts both ways, the sampler against diffusers' scheduler, the LoRA export through
diffusers' converter.

A one-off check on CPU also read BFL's real `flux-2-klein-9b-fp8.safetensors`: every key matches the port, the file
loads and a forward pass gives finite output.

On 23 December 2026 the real Base rendered clean samples and probes on an RTX 5090, and the fp8 Qwen3-8B file's text
features matched the original model's (cosine 0.998 or more on the prompt's tokens).

</details>

## FLUX.2 Klein 4B

FLUX.2 Klein 4B (since 3.33.0) is a model entry of its own (`flux2_klein4b`, shown as FLUX.2 Klein 4B) that reuses the
9B's code in `rulztrainer/flux2/`, parameterized by size: a 3072-wide DiT (24 heads of 128, 5 double and 20 single
blocks, 3.9B weights) that reads the Qwen3-4B text encoder (36 layers, 2560 wide) through the same layers 9, 18 and
27, so 7680 features per token.

The Flux2 VAE and its cached latents are the 9B's. Pick **FLUX-2-Klein-4B-Base**
([black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)) as the
model; **FLUX-2-Klein-4B** is the 4-step distilled model, for samples.

Unlike the 9B (non-commercial, gated), the 4B repos are Apache 2.0 and not gated: no login or license click is needed.

**Run so far:** short trainings on the real 4B weights and Qwen3-4B encoder, 6 pictures at 512 px: a LoRA (peak 13.1 GB
on an A40) and a full fine-tune in windows of up to 12 GB (peak 13.6 GB on an L40S). They show that it runs and saves, and
that the LoRA run resumes, not how good the result gets. **Not run yet:** a long training, and a trained LoRA in ComfyUI.

<details><summary>Files, and how it is told apart from the 9B</summary>

- **Files.** The default `files` source takes Comfy-Org/Flux-2-Klein-4B's `flux-2-klein-base-4b.safetensors` (7.75 GB
  bf16), `qwen_3_4b.safetensors` (8.0 GB bf16) and `flux2-vae.safetensors`, all ungated.
  - Only bf16 is offered for the diffusion model and the text encoder (its `qwen_3_4b_fp4_flux2` file is not read
    here); `transformer_quant: auto` quantizes for your GPU.
  - The `hf` source reads BFL's root file, `text_encoder/`, `tokenizer/` and `vae/`; with single files the tokenizer
    comes from the downloaded Klein repo or Qwen/Qwen3-4B (a few MB).
- **Told apart from the 9B** by the text-feature width of the file's `txt_in` (7680 against 12288), for single files
  and diffusers folders (`joint_attention_dim`), so a file of either size sets the right entry on its own.
  - A model entry that is handed the other size's file refuses it and names the entry to pick. Names count too: `4b`
    in a repo id or file name means this entry. FLUX.2 dev (15360 features, a guidance embedding) is refused by both.

</details>

<details><summary>Memory, samples and the wizard</summary>

- **Memory.** Auto thresholds are scaled from the 9B's, not measured on 4B: transformer bf16 from 20 GB, int8 from 10
  GB, else nvfp4 (weights 7.75, about 4.4 and 2.6 GB); text encoder bf16 from 12 GB, else int8 ConvRot.
- **Samples.** No distill LoRA exists for 4B, so `turbo_lora: auto` downloads nothing. Base samples 50 steps at CFG
  4.0 (the defaults of diffusers' `Flux2KleinPipeline`); the distilled FLUX-2-Klein-4B as `sample_model_path` takes 4
  steps at CFG 1 on the same schedule as the 9B's distilled model.
  - Training noise, the default targets, the block naming (`model.layers` is 25 blocks: 0-4 double, 5-24 single) and
    the saved LoRA keys (`diffusion_model.<module>.lora_A / lora_B`, alpha folded in, modelspec `Flux.2-klein-4b`)
    follow the 9B.
- **Wizard.** The learning rate, rank and noise recipe are Fizgig's 9B values reused (marked as such); nothing is
  measured on 4B yet.

</details>

<details><summary>What was checked without weights</summary>

Tested without weights (`tests/test_flux2_klein4b.py`): size detection from tiny state dicts and from the 4B config on
the meta device, both entries refusing each other's files, the distilled-name rule, the Qwen3-4B config, arch
detection from files and folders, downloads, caches, thresholds and the wizard text.

</details>

## Z-Image

Z-Image (since 3.34.0) is one model entry (`zimage`, shown as Z-Image) for both of Tongyi-MAI's checkpoints:
**Z-Image** ([Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image), Base, the one to train on and to
fine-tune) and **Z-Image-Turbo** ([Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo),
distilled to 8 steps). Both are Apache 2.0 and not gated.

It is a 6.15B single-stream DiT with 30 main blocks (plus 2 noise-refiner and 2 context-refiner blocks that stay in
memory), the Qwen3-4B text encoder (its second-to-last hidden layer) and the FLUX.1 VAE (16 channels; the FLUX.2 VAE,
also called `ae.safetensors`, is refused). LoRAs and full fine-tunes are supported.

- **Variant.** `zimage_variant` is `auto`, `base` or `turbo`. `auto` reads the model name: Turbo in it, and not
  De-Turbo (ostris' un-distilled Turbo, which is trained as Base), means Turbo. The variant sets the training adapter,
  the sample defaults and the fine-tune warning; the form shows the resolved value.

**Not run yet:** a training run on real Z-Image weights, a GPU, the real Qwen3-4B encoder, the adapters, and a trained
LoRA in ComfyUI.

<details><summary>Training adapter (Turbo only)</summary>

- **Training adapter (Turbo only).** A distilled Turbo drifts when a LoRA trains on it bare, so Turbo trains with a
  frozen adapter that is on for every step, off for samples and never saved (`training_adapter: auto`).
  - The default is
    [ShootTheSound/Fizgig-Z-Image-Turbo-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-Z-Image-Turbo-Training-Adapter)
    (Apache 2.0, about 70 MB, rank 16); ostris' v2 adapter
    ([ostris/zimage_turbo_training_adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter)) loads as a
    file.
  - Base gets none. Fizgig's A/B on a 170-photo character set (rank 16, 1e-4, 3000 steps, ArcFace likeness): no
    adapter 54.8, ostris v2 72.3, Fizgig's 78.1, ostris' with a glossier look. These are Fizgig's numbers, not RulZ AI
    Trainer's.

</details>

<details><summary>Defaults, wizard picks and samples</summary>

- **Defaults.** Training noise is logit-normal with Z-Image's shift of 3 built into the reference timesteps, so
  `timestep_shift` stays at 1 (the wizard and the review say so).
  - The default LoRA targets are the Linears of the 30 blocks (`q`, `k`, `v`, `o`, `ffn_up_gate`, `ffn_down`);
    `modulation` and `embed` are extras and off. For a character LoRA the wizard suggests rank 16 with alpha 16 at 1
    MP, learning rate 1e-4 on Turbo and 2e-4 on Base.
  - For a style it suggests CAME at 5e-5 on Turbo (rank 16) and Muon at 1.5e-4 on Base (rank 64). Other trainers'
    values (Fizgig: rank 16, 1e-4 to 2e-4 at 0.5 MP; ai-toolkit: rank 32, 1e-4; OneTrainer: 3e-4 with alpha 1).
  - For a full fine-tune the wizard suggests 5e-5 with Adafactor (Fizgig: 1e-5 changed nothing, 1e-4 was strong). A
    fine-tune of Turbo loses its few-step behaviour: fine-tune Base.
  - Since 4.86.0 a Turbo fine-tune keeps the training adapter on, as Fizgig does (never in the saved changes or the
    extracted LoRA).
- **Samples.** Turbo 8 steps at CFG 1; Base 30 steps at CFG 4 with a negative prompt (AI Toolkit's Base template;
  ComfyUI's template uses 25; Tongyi's own pipeline uses shift 6 and 28 to 50 steps).

</details>

<details><summary>Memory</summary>

- **Memory.** Fizgig's peaks for a rank-16 LoRA at 1 MP with gradient checkpointing and a preview included, on its own
  code (not measured on this port): bf16 17.2 GB, int8 12.3 GB, 4-bit 10.1 GB.
  - `transformer_quant: auto` follows them: bf16 from 22 GB, int8 from 10 GB, else nvfp4; a 12 GB card needs int8 with
    block swap.
  - A block is about 0.36 GB in bf16 and 0.18 GB in int8; weights are 12.3 GB bf16 and about 6.2 GB int8, and the text
    encoder takes 8 GB in bf16 (it only runs to cache the captions).

  | Quantization | Weights | Peak, rank 16, 1 MP (Fizgig) | Card |
  |---|---|---|---|
  | bf16 | 12.3 GB | 17.2 GB | 24 GB and up |
  | int8 | 6.2 GB | 12.3 GB | 16 GB; 12 GB with block swap |
  | 4-bit | about 3.6 GB | 10.1 GB | smaller cards (estimate) |

</details>

<details><summary>Files and ComfyUI</summary>

- **Files.** The default `files` source takes Comfy-Org's `z_image_bf16.safetensors` (Base) or
  `z_image_turbo_bf16.safetensors` (Turbo; `model_file_quant: nvfp4` takes its nvfp4 file, which Base does not have),
  `qwen_3_4b.safetensors` and `ae.safetensors`; the `hf` source reads the Tongyi-MAI diffusers folders. A file with
  Omni or Edit parts (`siglip_embedder`) is refused.
- **ComfyUI.** LoRAs are saved as `diffusion_model.layers.N.attention.to_q.lora_A.weight` and so on, with alpha, the
  layout ComfyUI's Z-Image loader maps (the same as Fizgig and ai-toolkit write); the form's own file names are the
  ones Comfy-Org lists, not yet confirmed against a download here.

</details>

<details><summary>What was checked without weights</summary>

The unit tests (CPU, tiny configs) cover the port against diffusers, the key layouts, the VAE scaling, the text
encoding, the adapter, the LoRA keys and the form's recommendations.

</details>

## Anima

Anima is **CircleStone Labs'** 2B anime and illustration model (made with Comfy Org; a Cosmos-Predict2 DiT with an LLM
adapter, the Qwen3 0.6B text encoder and the Qwen-Image VAE).

Pick **Anima** ([circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima), not gated) and train on Base:
the model card says LoRAs should be trained on it.

**Anima-2.9B** is the community's expansion of Base to 40 blocks (preview, by Gazingstars123, not affiliated with
CircleStone Labs): the same family, read from
[Gazingstars123/Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) (its text encoder and VAE are Anima's).

The model reads danbooru tags or prose; the card's quality prefix is `masterpiece, best quality, score_7, safe,` and
its negative prompt `worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts,
chromatic aberration` (the default negative for Base previews).

**Licence.** Anima is under the CircleStone Labs Non-Commercial License, with NVIDIA's Open Model License beneath it:
non-commercial use.

A LoRA trained on it is a derivative under the same licence (every saved LoRA carries the licence's name, link and a
notice in its metadata, which the model card dialog starts from), and images made with it may be used commercially.
The wizard's card and the review say so. Anima 2.9B is a community model under the same licence.

**Not run yet:** a training run on real Anima or Anima 2.9B weights, a GPU, the real Qwen3 0.6B encoder with the real
adapters, a render on Turbo, and a trained LoRA in ComfyUI.

<details><summary>Files</summary>

- **Files.** The `files` source takes `anima-base-v1.0.safetensors` (3.99 GB), `qwen_3_06b_base.safetensors` (1.14 GB)
  and `qwen_image_vae.safetensors` (0.24 GB) from `circlestone-labs/Anima`: about 5.4 GB. The `hf` source reads the
  same three files from a copy of the repo.
  - Tokenizers (a few MB) come from `circlestone-labs/Anima-Base-v1.0-Diffusers`. The 2.9B's single file is 5.57 GB
    (about 7 GB with the text encoder and VAE). Only bf16 files are read: fp8 Anima files train badly
    (community reports) and are refused, as is a GGUF.

</details>

<details><summary>Previews on Anima Turbo, and their own text cache</summary>

- **Previews on Anima Turbo.** The card says to generate on Turbo (`anima-turbo-v1.2.safetensors`, 3.99 GB, 10 steps
  at CFG 1, 8 to 12 per the card).
  - The wizard sets `sample_model_path: circlestone-labs/Anima-Turbo` (downloaded, or the v1.2b as
    `circlestone-labs/Anima-Turbo-v1.2b`, or a file of yours) and your Base LoRA is copied onto it for samples and
    probes.
  - Clear it to preview on Base (20 steps at CFG 4.5; Fizgig's number: the card says 30 to 50 steps at CFG 4 to 5).
- **Why the preview text is cached separately.** The DiT does not read the Qwen3 features: an LLM adapter inside the
  file turns them (and the caption's T5 token ids) into the context each cross-attention reads.
  - The trainer caches that adapter output, so a text cache is tagged by a fingerprint of the adapter's weights
    (`..._512_anima_wo_<fingerprint>`).
  - **Anima Turbo's adapter is not Base's**, so the sample and probe prompts are encoded a second time with Turbo's
    text encoder (a short pass; a log line says so) and every render reads that cache (`Arch.sampling_text_cfg`); the
    training captions keep Base's.
  - Without a sampling model, or with one that has Base's adapter, nothing is cached twice.
  - The cache length is always 512 rows (`max_token_length` is set to 512 on Anima), and a DiT file that is not on the
    machine yet gets a tag no fingerprint can equal (`_r<hash>`), so its caches are made again once the file is there.

</details>

<details><summary>Anima 2.9B</summary>

- **Anima 2.9B.** 40 blocks, read from the file; the Turbo checkpoint and the Turbo LoRA are 28-block files, so
  `sample_model_path` set to Turbo with a 2.9B model is refused (*previews render on 2.9B itself*), and the wizard
  clears it.
  - A LoRA with blocks past the model's (a 2.9B LoRA on 28-block Base, in `resume_from`, `sample_lora` or the LoRA
    tester) is refused with the block number: load it on 2.9B.
  - A Base LoRA on 2.9B is not detected by its keys (its blocks are a subset); the 12 added blocks sit between Base's,
    so it would not mean what it did.

</details>

<details><summary>LoRA layers and file format</summary>

- **LoRA layers.** The default is Fizgig's: q, k, v and output of both the self- and the cross-attention, and the
  MLP's two layers of every block (10 Linears a block, 280 on Base). `modulation` (the AdaLN layers) and `embed`
  (patch and timestep embedders, the final layer) are extras and off.
  - **The LLM adapter is never a target**: no group reaches it, a `lora_targets` entry naming it is refused, and a
    LoRA file with adapter layers is refused (a LoRA there would train and render against different contexts). A
    trained text projection is not offered (the adapter is the text side).
- **File format.** LoRAs are saved in kohya's layout, as sd-scripts writes Anima LoRAs:
  `lora_unet_blocks_0_self_attn_q_proj.lora_down.weight`, `.lora_up.weight` and `.alpha`. ComfyUI maps
  `lora_unet_blocks_N_...` onto `diffusion_model.blocks.N....`. (`lora.py`'s kohya export and import, written for
  SDXL, take any module name now; a model opts in with `kohya_plain_names` for sampling LoRAs.)

</details>

<details><summary>Recipe (the wizard's picks)</summary>

- **Defaults** (Fizgig's Anima presets, whose values are the community's, not yet measured by him or here). Character
  and object: rank 16 with alpha 16, **Muon at 1e-4**, about 50 epochs (1000 to 4000 steps), 1 MP, weight average
  0.98.
  - Style: rank 16 with **CAME at 5e-5** (`optimizer: came`), as Fizgig's Anima Style preset; the wizard's pick was
    AdamW8bit before, and CAME has not run on a real model in RulZ AI Trainer yet.
  - Training noise is logit-normal and unshifted (`timestep_sampling: reference`); the sampler's shift of 3 is built
    in. The card's own rate is a light 2e-5 (Fizgig's Official preset: rank 32, 30 epochs).

</details>

<details><summary>Memory</summary>

- **Memory.** Fizgig's peaks for a rank-16 LoRA at 1 MP with gradient checkpointing and previews, on its own code (not
  measured on this port): Base bf16 8.9 GB, int8 7.3 GB, 4-bit 6.6 GB; Anima 2.9B 8.3, 6.0 and 5.0 GB (an L40S run).
  - The plan counts them as the weights on the GPU (bf16 4.4, int8 2.8, 4-bit 2.1 GB) plus the flat 4.5 GB step
    allowance, which gives Fizgig's three Base figures; for the 2.9B it counts his planning figures (9.4, 7.7 and 6.9
    GB: his planner puts the 2.9B above Anima, though his measurement was lower), as weights of 4.9, 3.2 and 2.4 GB
    plus the same allowance.
  - `transformer_quant: auto` picks bf16 from 12 GB, int8 from 8 GB, else nvfp4. Only the blocks' attention and MLP
    Linears are quantized; the modulation, embedders and adapter stay bf16. The text encoder (0.6B) runs in fp32 and
    is unloaded after caching.

</details>

<details><summary>Not supported, and shared latents</summary>

- **Not supported.** A full fine-tune (refused: the extraction's kohya export and the generic path have not run on
  Anima), `train_text_embedder`, LoKr, OFT and DoRA (the file is kohya's plain `lora_down` / `lora_up` layout, as for
  SDXL; PSOFT and HRA save exactly that layout and are allowed), a quantized text encoder (`text_encoder_quant` other
  than `auto` or `none`), the Turbo-LoRA previews Fizgig has (use the Turbo checkpoint as the sampling model instead).
  - A kohya file also means the LoRA tester runs Anima LoRAs on one device and without seed soups, as for SDXL.
- **Latents.** The Qwen-Image VAE is read exactly as for Krea 2, so the two families share their latent caches
  (`_qwenvae`).

</details>

<details><summary>What was checked without weights</summary>

The unit tests (CPU, tiny configs and the released files' real tensor names and shapes) cover the port against
reference values, the loaders' refusals, the adapter fingerprint, the two text caches, the LoRA keys and the form's
recommendations.

</details>

## Ostris MGIT (experimental preview)

Ostris MGIT is **Ostris'** (the maker of ai-toolkit) picture model that is not a diffusion model: a MaskGIT with 36
Qwen3 blocks of width 4096. A picture is written as a grid of 8 codes for each 16 px square (64000 possible codes),
and the model is trained by hiding some of the codes and guessing them.

Pick **Ostris-MGIT-Preview** ([ostris/ostris_mgit_preview](https://huggingface.co/ostris/ostris_mgit_preview),
Apache-2.0, not gated). Experimental: it trained a person's face in short tests here; the defaults are ai-toolkit's,
not tuned.

**It is a preview whose weights will change.** A LoRA belongs to the weights it was trained on: when Ostris updates
the file, train again, and keep the file's name or date with the LoRA.

- **ComfyUI.** The LoRA needs Ostris' custom nodes,
  [ComfyUI-Ostris-MGIT](https://github.com/ostris/ComfyUI-Ostris-MGIT) (*MGIT Checkpoint Loader* and *MGIT Sampler*)
  and goes in with ComfyUI's normal LoRA loader (model only). Tested with LoRAs trained in bf16 and in int8: all 252
  layers load, and the pictures show the trained face.
- **Credits and licences.** The model is Apache-2.0. The training method (masked code loss, decoded-picture loss,
  timestep recipe, sampler) follows Ostris' ai-toolkit (`ostris_mgit.py`, MIT); the SigLIP 2 model is Google's.

<details><summary>Files</summary>

- **Files.** One file, `ostris_mgit_preview.safetensors` (about 17 GB), and a `tokenizer/` folder next to it.
  - The text side (a Qwen3 word table, read from the file and kept on the CPU) and the image tokenizer are inside the
    file, so the `files` source takes only the one file, and the `hf` source downloads it with `config.json` and
    `tokenizer/`.
  - The start check lists the file under "Downloads on start"; make sure the disk has room for it before the first
    run. The decoded-picture loss downloads `google/siglip2-base-patch16-naflex` once.

</details>

<details><summary>How a step, the extra loss, previews and sizes work</summary>

- **What a step is.** There is no noise and no timestep. A step hides a share of the codes (the "sigma") and the model
  guesses them; hidden codes go into the model as -1. `timestep_sampling: reference` is ostris' recipe: the share is
  drawn evenly (through the run's shift settings), and `mgit_first_step_chance` (0.1) of the steps hide every code, as
  the first step of generation does. The Wizard sets it, with the shift at 1.
- **The extra loss.** The guesses are decoded to a picture and compared with the real one in a SigLIP 2 model's
  features (`mgit_feature_weight` 1.0, only for pictures with at least `mgit_feature_cutoff` 0.2 of their codes
  known). It costs about 1.5 GB of GPU memory at 1 MP, and the steps that use it (about 7 in 10) take 70 to 80%
  longer; set the weight to 0 to turn it off.
- **Previews.** 30 steps at CFG 3.5, 1024 px, on the model itself (no turbo LoRA, no sampling LoRA). Each step picks
  the hidden codes at random at a temperature that goes in a line from `mgit_temperature` (1.0) to
  `mgit_temperature_end` (0.2). Remote renders keep both in their recipe, so a render on another machine is not mixed
  with another temperature.
- **Text and sizes.** Prompts are cut at 256 tokens (`max_token_length` may lower this, never raise it). Picture sizes
  are multiples of 32.

</details>

<details><summary>LoRA layers, recipe and precision</summary>

- **LoRA.** On the attention (q, k, v, o) and the feed-forward (gate, up, down) of the 36 blocks, 252 layers, written
  as ai-toolkit does (`diffusion_model.language_model.layers.N.self_attn.q_proj.lora_A.weight`).
  - Rank 16, alpha 16 and AdamW8bit at 1e-4 are the Wizard's picks (ai-toolkit's values; 4e-4 scored the same in one
    run). Precision: bf16 linears; quantization (int8 ConvRot, nvfp4) is for the blocks' linears only. `auto` picks
    bf16 from 22 GB of GPU memory, int8 from 14 GB, else nvfp4.

</details>

<details><summary>Training maps, region sweeps and held-out photos (4.123.0)</summary>

- **Readings (4.123.0).** The training maps, the region sweeps and the held-out photos work, also on the second GPU
  (`maps_async`, `sweep_async`) and in a race one after another (sweeps only; maps stay off in a race, as for every
  model). They only read: nothing about training changes. There is no noise here, so a reading hides a share of the
  picture's codes and counts how well the model guesses them.
  - The three levels are named for what they hide: 25%, 50% and 75% of the codes hidden (the viewers say "Hidden"
    where they say "Noise" for other models), and the log says "hidden shares".
  - A region's number is the part of the code list the model still hesitates between: 1 means no idea, a small number
    means it knows. "Learned" is how much shorter that list got since the first reading, so the cross-entropy itself
    is not shown (it moves only 1 to 2% in a whole run).
  - The maps show one value per image token (2 by 2 code positions): "Not learned yet" is the same number, "Where the
    LoRA acts" is how far the LoRA moves the model's guess (0: the same guess, 1: an entirely different one), and the
    trigger word's attention is read from the model's own blocks.
  - Only hidden codes count; a code the model was told does not. The numbers compare between MGIT runs only, not with
    another model. A region with fewer than 16 hidden codes at a level gets no reading there.
  - With a second GPU of another size, set `transformer_quant` yourself: `auto` picks the precision for each card, and
    the two would read slightly differently. What they showed on the real model is under
    [Measured readings](#measured-readings-ostris-mgit) below.

</details>

<details><summary>What is switched off, and what stays on</summary>

- **Switched off, with the reason shown** (see [Settings a model cannot use](#settings-a-model-cannot-use)):
  - LoRA Isolation's trigger-free pass (`dop_weight`), the region prior, the identity and body losses
  - reward steps
  - the attention and alignment boosters
  - `keel5_fb` / `keel3_fb` / `hull` and Keel's face gain
  - Band loss and the min-SNR and sigma-sqrt weightings
  - turbo, sampling and training adapters
  - a full fine-tune, edit pairs, video frames
  - parallel races
  - region watch and steering, region class weights and element boost (they change or read the step's loss region by
    region, not built for this model)
  - the held-out best checkpoint, the held-out stop and Keel's lookahead on the held-out score (likeness stopped
    rising before that score did, see below)
  - EVA start and a trained text projection

  Resolution shift and text-encoder quantization are ignored. Left on: region weights (face and person), the loss
  watch, per-photo learning rates, a regularisation dataset, caption dropout, flips, batch and accumulation, the
  timestep modes, the weight average, weight noise, races one after another, probes, samples, resume, and the readings
  above.

</details>

<details><summary>Measured speed, memory and likeness (2026-12-16)</summary>

**Measured (2026-12-16, RTX 5090, rank 16, 1 MP, batch 1, previews and probes included).**

| Precision | Peak, every block checkpointed | Seconds a step | Peak with memory to spare | Seconds a step |
| --- | --- | --- | --- | --- |
| bf16 | 19.2 GB | 0.70 | 25.0 GB | 0.55 |
| int8 | 12.2 GB | 0.55 | 19.3 GB | 0.50 |
| nvfp4 | 9.2 GB | 0.63 | 16.3 GB | 0.54 |

With block swap: int8 with 18 blocks swapped 8.6 GB (0.57 s), nvfp4 with 14 blocks swapped 7.5 GB (0.61 s), measured
with previews but without probes.

On a small set of portraits of one person, face likeness (the probes' raw score) rose from 18% on the untrained model
to about 40% after 200 to 600 steps and 45% at step 2000 in bf16; a photo's best match among the other photos is
typically 84%. int8 reached 45% at step 600. nvfp4 scored lower: 28% at step 200, against 37% in bf16 and 42% in int8.
These are single runs on one set.

Not run yet: a card smaller than 32 GB, two GPUs, self-training, styles and objects, LoRA types other than plain LoRA.

</details>

### Measured readings (Ostris MGIT)

Two runs of 1200 steps that differ only in the seed (2026-12-16, RTX 5090, int8, rank 16, 1 MP, 25 training photos and
4 held-out photos of one person, a sweep every 100 steps). "Learned" since the first sweep, first run / second run,
and the likeness probes' raw face score (4 pictures a probe; the untrained model scored 21.5%):

| Step | Face, training photos | Face, held-out photos | Subject, training photos | Subject, held-out photos | Likeness |
| --- | --- | --- | --- | --- | --- |
| 200 | 5.7 / 5.7% | 5.6 / 6.0% | 3.0 / 2.7% | 3.1 / 2.6% | 39.5 / 35.8% |
| 400 | 8.2 / 8.5% | 6.7 / 7.3% | 4.1 / 4.0% | 3.6 / 3.5% | 39.3 / 41.6% |
| 600 | 11.4 / 11.4% | 8.1 / 8.4% | 5.8 / 5.3% | 4.6 / 4.2% | 34.7 / 42.3% |
| 800 | 14.3 / 14.1% | 8.9 / 8.7% | 7.1 / 6.9% | 5.2 / 4.7% | 37.7 / 43.1% |
| 1000 | 16.9 / 16.7% | 9.2 / 9.2% | 8.2 / 8.3% | 5.4 / 5.4% | 42.5 / 37.1% |
| 1200 | 19.2 / 18.9% | 9.3 / 9.6% | 9.5 / 9.5% | 5.9 / 6.0% | 38.9 / 38.3% |

<details><summary>What the numbers say</summary>

- **The order is as expected:** the face learns most, then hair and skin, then clothes; the background stays within
  about 1% of zero.
- **The gap is the useful part.** From about step 700 the face on the held-out photos hardly moves while the training
  photos keep climbing at the same pace: from there the LoRA mostly learns those photos.
- **How far to trust a number:** the two seeds were never more than 0.7 points apart on the face and 0.5 on the
  subject (clothes 1.6, background 1.1). Two starts with the same seed, one of them without face scoring, were up to
  1.1 points apart on the face. Read a difference under about 1 point as noise.
- **It does not pick the best checkpoint.** Likeness was at about 40% by step 200 to 400 and then only went up and
  down by a few points, while the held-out subject score kept creeping up until step 1200. That is why nothing acts on
  it.
- **Maps:** "Where the LoRA acts" was strongest on the eyes, nose and mouth, and the trigger word pointed at the
  person and their clothes. "Learned" was clear on the face and speckled elsewhere, where single codes go up and down
  by chance.
  - Without the trigger word in the caption the LoRA acted as strongly as with it (0.99 to 1.00 times), which says
    little here: 25 to 75% of the photo's codes stay visible in this test, so the face itself already tells the LoRA
    who it is. It does not show what a prompt without the word gives.
- **Cost:** 7.6 seconds a sweep of 29 photos, 5.5 seconds for the maps of 4 photos with the trigger-free pass, 19.4 GB
  peak for the whole run with every block kept in memory.

</details>

Not run: the readings on a second GPU, in bf16 or nvfp4, and with block swap.

## FLUX 3 Klein

RulZ AI Trainer trains text-to-image LoRAs for Black Forest Labs' FLUX 3 Image Klein
([black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base)): a
5.5B DiT in which the caption and the image each pass through 5 blocks of their own, then 28 joint blocks over both
(parallel attention + SwiGLU blocks, per-mode timestep modulation, 4-axis RoPE), with the Qwen3-VL-4B text encoder of
Krea 2 / FIBO 2.0 and the Flux2 VAE of MOSS-Image / FIBO 2.0.

Pick **FLUX-3-Klein-Base** as the model; **FLUX-3-Klein** is the 16-step distilled model (a flow map: each step also
gets the timestep it jumps to), for samples only.

- **Gated repos.** All of BFL's Klein repos (the single files too) are gated with automatic approval: accept the FLUX
  Kommunity License on the model page once with your Hugging Face account and log in (`hf auth login`). A download
  that is refused says so and links the page to accept.
- **Recipe** (BFL's, which the setup wizard suggests): about 20 images at 1 MP with a trigger word, rank 32 / alpha
  32, learning rate 1e-4 with 200 warm-up steps then constant, 4000 steps, a checkpoint every 250. BFL trains with
  AdamW betas (0.9, 0.95); the trainer's AdamW uses PyTorch's (0.9, 0.999).
- **Captions.** Klein is meant to be prompted through BFL's 9B prompt upsampler
  ([flux-3-image-klein-pup](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup)), which the trainer does
  not run: write full scene captions (framing, subject, background, lighting), for the dataset and the sample prompts.
- **Licence**: the FLUX Kommunity License: non-commercial use, plus commercial use of outputs for companies under
  US$5M revenue, with restrictions; its commercial exception does not cover every kind of fine-tuning or distribution,
  so read it before sharing or selling a LoRA. The text encoder is Apache-2.0.

<details><summary>Files and memory</summary>

- **Files.** By default the model comes as BFL's own ComfyUI files
  ([black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy),
  int8 ConvRot; there is no Comfy-Org repackage): the diffusion model (5.8 GB file, 5.1 GB loaded), the Qwen3-VL-4B
  text encoder (4.9 GB, the same model Krea 2 and FIBO 2.0 load) and `flux2-vae`.
  - The diffusers repo (`model_source: hf`) works too and downloads only `transformer/`, `text_encoder/`, `vae/` and
    the configs (about 20 GB; not BFL's root single files or the fp8 / nvfp4 variants).
  - `transformer_quant: auto` keeps a bf16 model bf16 on a 16 GB card (15 GB and up), int8 from 9.5 GB, nvfp4 below.
- **Memory**, measured on an RTX 5060 Ti (16 GB) with the real shapes and random weights (not yet a real-weights run):
  a rank-32 step on the default targets at 1 MP with gradient checkpointing and AdamW peaked at 12.2 GB reserved in
  bf16 (5.6 s per step), 7.8 GB in int8 (4.9 s) and 6.0 GB in nvfp4 (4.7 s); one sampling forward at 1 MP took 1.5 s
  in bf16.

</details>

<details><summary>LoRA targets, text features and latents</summary>

- **LoRA targets**: the usual groups (`q`, `k`, `v`, `o`, `ffn_up_gate` = `mlp_in`, `ffn_down` = `mlp_out`) apply to
  the 28 joint blocks, and with `mode_blocks` (on by default) to the 10 per-mode blocks too; `modulation` adds the
  per-mode shift / scale / gate projections, `text_in` the text projection, `embed` the image / timestep embedders and
  the final layer. `lora_blocks` counts the joint blocks (0-27).
- **Text features** follow diffusers' `Flux3TextEncoderStep`: the prompt as one user turn of Qwen3-VL's chat template,
  right-padded to a multiple of 80 tokens with the padding masked inside Qwen3-VL (its position ids set to 1), hidden
  layers 4, 8, ..., 32 stacked per token ([S, 20480]). The model attends to that padding, so the cache keeps the whole
  window; `max_token_length` (1024) caps it (the pipeline allows 8192).
- **Latents** are the Flux2 VAE's, normalized as MOSS-Image and FIBO 2.0 do: they share the latent cache. Buckets are
  multiples of 16 px.

</details>

<details><summary>Samples</summary>

- **Samples.** There is no turbo LoRA: Base samples like BFL's pipeline, 50 steps at CFG 3.5 with the fixed shift 6.93
  (about 2.5 minutes per 1 MP preview on a 16 GB card).
  - For quick previews set the distilled `black-forest-labs/flux-3-image-klein` (only its `transformer/` is
    downloaded, 11 GB) or a `-comfy` `flux3-image-klein-*.safetensors` file as `sample_model_path` and sample 16 steps
    at CFG 1: the Base LoRA is copied onto it.
  - The community's few-step LoRAs for Base (31 Oct 2026) need their own ComfyUI nodes or call themselves a quick
    experiment, so none is wired in.

</details>

<details><summary>Export, and using the LoRA in diffusers</summary>

- **Export** keeps BFL's module names under `diffusion_model.` with `lora_A` / `lora_B` and the alpha folded into
  `lora_B` (the `folded` export format, no `.alpha` keys): ComfyUI's LoRA loader maps them onto Base and the distilled
  model (onto the fused `qkv` of the int8 files too), and diffusers' Flux3 loader converts them (it refuses `.alpha`
  keys).
  - The trained alpha is kept in the file's metadata, so `resume_from` continues where it left off.

```python
import torch
from diffusers import ModularPipeline  # needs peft for load_lora_weights
pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")  # distilled: 16 steps, no CFG
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe(prompt="<trigger>, <a full scene caption>", output="images")[0]
```

</details>

<details><summary>What was verified without the weights</summary>

Verified without the weights: `tests/test_flux3.py` checks:

- the port against diffusers' `Flux3Transformer2DModel` (tiny random weights in fp32, a padded batch against each
  sample alone, the flow map's target timestep)
- the real Klein files' 357 key names and shapes (from their safetensors headers) against the model the port builds
- the diffusers layout as the inverse of diffusers' own converter
- ComfyUI's fused-qkv layout
- an exported LoRA merged into diffusers' weights through diffusers' own Flux3 LoRA key conversion
- the schedule against `FlowMatchEulerDiscreteScheduler`
- the prompt template against Qwen3-VL's chat template
- the downloads

With the real Qwen3-VL-4B and Flux2 VAE weights (FIBO 2.0's copies), the cached text features and latents are bit for
bit what diffusers' Flux3 pipeline computes.

</details>

## Ideogram 4.6

RulZ AI Trainer trains text-to-image LoRAs for Ideogram 4.6 dev, the Ideogram 4 backbone (9.3B, 34 blocks, the same
Qwen3-VL-8B text features and Flux2 VAE) plus a reference-picture path for editing. Pick **Ideogram-4.6** as the
model. Editing (before / after pair) training is not in this release, nor are slider LoRAs; a full fine-tune is
untested.

- **Files.** The diffusion model comes from
  [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), which is gated:
  accept the Ideogram 4.6 Non-Commercial licence on its page and set a Hugging Face token. int8_convrot (9.59 GB) is
  the default and trains on one 16 GB card; bf16 is 18.56 GB. There is no fp8 or nvfp4 file; the trainer makes nvfp4
  on load when a card needs it.
  - The text encoder is Ideogram 4's (Comfy-Org/Qwen-Image-2.1) and the VAE is the Flux2 VAE from the ungated
    Comfy-Org/Ideogram-4. `auto` quantization: bf16 from 30 GB of card memory, int8 from 15, else nvfp4.
- **Samples** are 12 steps at CFG 1 (Ideogram's V4_6_TURBO_12 sampling): one pass per step, no unconditional model, so
  the negative prompt is not used. There is no turbo LoRA.
- **LoRAs** are saved in Ideogram 4's layout; ComfyUI needs Ideogram 4.6 support to load them.
- **Licence**:
  [Ideogram 4.6 Non-Commercial](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL).
  Read it before sharing a LoRA or using images commercially.

<details><summary>Captions and timesteps</summary>

- **Captions.** Plain captions go to the text encoder as written (4.6 reads plain prompts); they are not wrapped into
  JSON as for Ideogram 4. Ideogram's guide says JSON captions train best for text-to-image, and a same-name `.json`
  wins over the `.txt`. A dropped caption and the negative prompt are the empty prompt through the chat template.
- **Timesteps.** `timestep_sampling: reference` is Ideogram's official 4.6 distribution (diffusers' trainer):
  logit-normal, mean 1 shifted by the picture's size, std 1.

</details>

<details><summary>Wizard setup</summary>

- **Wizard setup** (Ideogram's recipe and Fizgig's values; none has been run in RulZ AI Trainer yet): LoRA rank 16,
  alpha 16, AdamW8bit at 1e-4 (Fizgig's tested Fast preset used rank 16 at 1e-4 to 2e-4; Ideogram's own recipe is rank
  256, AdamW at 1e-5, batch 48 on 8 GPUs), `reference` timesteps, batch size 1.
  - A **character** (since 4.147.0, after the community's 4.6 character runs, not run here either) trains a rank-128 /
    alpha-128 LoRA with plain AdamW at 1e-5 (adamw8bit on a card under 22 GB) at 1024 px for 4000-7000 steps:
    AdamW8bit at 1e-4 burnt and distorted a character very quickly, and the best real-person runs used rank 128 at
    1e-5 at 1024 px only, with no overbaking at 5000 steps.

</details>

<details><summary>Training adapter</summary>

- **Training adapter.** On by default since 4.83.0: `training_adapter: auto` downloads Fizgig's
  `fizgig_ideogram_4.6_training_adapter_v2.safetensors` (rank 4, 21 MB; v2 since 4.154.0, as in Fizgig since
  2026-12-10) from
  [ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter),
  on at strength 1 while the LoRA trains, off for samples and probes, never saved.
  - Fizgig's test of v1 (24 photos of one person): close-up likeness at epoch 20 was 81.8 with it and 71.4 without,
    and skin kept its texture; the two met by epoch 70.
  - In his v1-against-v2 comparison v2 kept more skin texture and followed the lighting better, v1 was a little ahead
    on likeness. v1 (`fizgig_ideogram_4.6_training_adapter.safetensors`, rank 16, 85 MB) is still in the repo:
    download it and set *Training adapter* to the file to use it. Not compared here yet.
  - A full fine-tune keeps it on too, as Fizgig trains it (never in the fine-tune's saved changes or the LoRA
    extracted from them); *Training adapter: none* turns it off.
  - To try ostris' adapter instead, download `ideogram46_training_adapter_v1.safetensors` from
    [ostris/ideogram_4_training_adapter](https://huggingface.co/ostris/ideogram_4_training_adapter) and set *Training
    adapter* to that file.

</details>

## Ideogram 4

RulZ AI Trainer trains LoRAs for [Ideogram 4](https://github.com/ideogram-oss/ideogram4), Ideogram's 9.3B
flow-matching DiT: 34 single-stream blocks over one text + image sequence (width 4608, 18 heads of 256, SwiGLU 12288,
a 512-wide AdaLN, q/k RMSNorm, 3-axis interleaved MRoPE), conditioned on 13 layers of Qwen3-VL-8B-Instruct side by
side (53,248 features per token) and decoding through the Flux2 VAE.

Pick **Ideogram-4** as the model.

- **Licence**: the Ideogram Non-Commercial Model Agreement. Non-commercial use only; a LoRA trained on Ideogram 4 is a
  Model Derivative under the same terms (share it with the agreement and the notice it asks for), and generating
  images for revenue-generating products is not a non-commercial purpose either.

The wizard's character setup follows community reports, and none of these settings has been run in RulZ AI Trainer
yet. Samples here only approximate Ideogram's pipeline: judge final checkpoints in ComfyUI.

<details><summary>Files, formats and memory</summary>

- **Files.** There is no bf16 release: Ideogram publishes fp8 weights (per-row scales) and nf4.
  - By default the model comes as Comfy-Org's single files
    ([Comfy-Org/Ideogram-4](https://huggingface.co/Comfy-Org/Ideogram-4)): the diffusion model in int8 ConvRot (9.6
    GB; fp8_scaled 9.3 GB and nvfp4_mixed 5.5 GB are the other formats), its Flux2 VAE (0.34 GB) and the Qwen3-VL-8B
    text encoder from [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) (int8 ConvRot 9.4
    GB): Ideogram 4 uses the same Qwen3-VL-8B (identical norms and embeddings, the projections within the fp8
    rounding) and the same tokenizer.
  - Measured on 16 rows per layer against the release's fp8: the int8_convrot file is within 0.9% (as the trainer's
    own int8 of the release), fp8_scaled 3.7-3.9% on the block layers and 19% on `input_proj` (its per-tensor scale of
    1 leaves the small weights in fp8's subnormal range), and nvfp4_mixed keeps its non-block layers in that same fp8:
    train from int8_convrot (for nvfp4, `transformer_quant: nvfp4` on the int8 file or the Hugging Face release keeps
    those layers exact).
  - The Hugging Face source (`model_source: hf`) reads
    [ideogram-ai/ideogram-4-fp8](https://huggingface.co/ideogram-ai/ideogram-4-fp8) (gated: accept the agreement and
    `hf auth login`) or its ungated mirror [unsloth/ideogram-4-fp8](https://huggingface.co/unsloth/ideogram-4-fp8):
    18.2 GB of it (transformer 9.29 GB, text encoder 8.78 GB, VAE 0.17 GB), not the unconditional model or the
    mirror's second copy of the text encoder.
  - The fp8 weights are dequantized on load (about 19 GB of RAM while loading, an estimate: 2 bytes per weight) and
    quantized again for the GPU; `transformer_quant: auto` gives bf16 (about 18.6 GB) on 32 GB cards, int8 (9.6 GB) on
    16 GB ones and nvfp4 (5.5 GB) below, estimates from the file sizes, not measured runs.
  - The nf4 repos (diffusers' attention names, bitsandbytes nf4) load too, at nf4's precision (about 10% per weight).

</details>

<details><summary>The unconditional model</summary>

- **The unconditional model.** Ideogram's pipelines guide with a second transformer, `unconditional_transformer`: the
  same architecture and size (9.29 GB), its own weights (they differ from the conditional model's by about 0.1-8% per
  tensor, a separately trained model, not a copy), run on the image tokens alone with no text. LoRAs train on the
  conditional model only; the unconditional one is not downloaded.

</details>

<details><summary>Captions: JSON or plain text</summary>

- **Captions.** Ideogram 4 was trained on structured JSON captions (the schema is in Ideogram's
  [prompting guide](https://github.com/ideogram-oss/ideogram4/blob/main/docs/prompting.md); plain prompts "will not
  work" there and are rewritten by an LLM first).
  - A same-name `.json` caption is used as it is (compacted, key order kept), and what Ideogram's caption verifier
    would flag is logged; a plain `.txt` caption is wrapped into the smallest caption the schema allows,
    `{"high_level_description": <caption>, "compositional_deconstruction": {"background": "", "elements": []}}`.
  - The trigger word goes where the subject is described: in front of the first object element's `desc`, or as an
    object element of its own. A template around a JSON caption (the crop augmentation's "close-up portrait photo of
    {caption}") goes into its `high_level_description`.
  - Caption dropout trains on the empty caption (the same JSON, empty). The cache keeps 104 KiB per token (13 layers x
    4096 bf16): 4.4 MB for a short wrapped caption, 17-110 MB for JSON captions of 165-1077 tokens like the guide's
    examples; set `max_token_length: 2048` (Ideogram's limit) for long ones.
  - Short plain captions have a known cost on this model: users of other trainers report that Ideogram 4 then starts
    by predicting its built-in refusal image, so the starting loss is very high for a few hundred steps, and that it
    still learns.
  - When most of a run's pictures have a plain `.txt` caption with a median under 20 words, the log warns once at the
    start. A structured `.json` caption or a richer description lowers it. The wrapper above is still a short caption,
    and whether it avoids the effect is untested here.
  - What trainers report about which style to use is disputed (community reports, none of it tested in RulZ AI
    Trainer): for one character several got equal or better results with plain natural-language captions, while JSON
    with correct boxes is what a multi-character LoRA needs, and a bad JSON caption hurts more than plain text.
  - Boxes are `[y_min, x_min, y_max, x_max]` normalised 0-1000 whatever the training resolution (they do not change
    with it), and vision captioners often swap x and y, so check them. Do not caption traits that should always appear
    (tattoos, a default outfit, hair or eye colour).
  - In a JSON caption, put the full caption and the trigger in `high_level_description` and only the trigger in the
    character element: a colour palette there shifts hair colour. Test the LoRA with prompts in the same style as the
    captions.
  - A plain "woman" or "man" (or a real name) works better as the trigger word than a made-up token, which got printed
    as text in the picture.

</details>

<details><summary>Character setup (community reports)</summary>

- **Character setup (community reports).** The wizard's character defaults for Ideogram 4 follow what several trainers
  reported on Ideogram 4 character LoRAs. None of these settings has been run in RulZ AI Trainer yet, so treat them as
  a starting point to race against your own:
  - *Adapter*: a LoKr at factor 4. It beat a rank-64 LoRA and factor 8 on moles and tattoos, and its file is about 1
    GB; factor 8 or a rank 32-64 LoRA was fine for simple subjects. This trainer's LoKr is full rank in LyCORIS's
    sense (`w1` a small matrix of the factor's size, `w2` the whole rest, no low-rank split), which is what "full
    rank" meant in the reports.
  - *Optimizer*: Automagic 3 starting at 1e-5 (it raises the rate itself; higher starts baked in artifacts, and it is
    for small sets: on hundreds of images it climbed far too high).
    - `automagic_min_lr` stays at 2e-5, which is not below the start rate, so the trainer lowers the floor to a fifth
      of the start, 2e-6.
    - With isolation on, the trainer trains an Automagic pick as AdamW (DOP's pull-back drives Automagic's rate to its
      floor), so the wizard then picks AdamW8bit at 5e-5, the reported range being 5e-5 to 8e-5 (1e-4 borderline, 2e-4
      destroyed a model by step 1500).
    - For a style, AdamW8bit at 8e-5 learned one where Automagic 3 did not (one report).
  - *Timesteps*: logit-normal, the nearest here to AI Toolkit's "weighted" timesteps that most of them used. Linear
    and sigmoid were reported too, and which is better is disputed. Resolution shift stays on.
  - *Resolution*: 512 + 768 + 1024 px buckets (0.25, 0.5, 1 MP; 0.5 MP stands in for 768 px). Training at 256 alone,
    or at 512 alone with a quantized model, did not learn.
  - *Batch size* 1: larger batches spiked memory and trained oddly.
  - *Steps*: about 200 per picture (images x repeats), 3000 to 8000 in all. A first likeness showed at 1500-3000;
    tattoos and fine marks needed 5500-7000. Save a checkpoint every 250 steps and compare several: some middle
    checkpoints failed while their neighbours were fine, and overtraining showed as artifacts and baked colour, not as
    a collapse.

</details>

<details><summary>Text features, latents and timesteps</summary>

- **Text features** follow `Ideogram4Pipeline.encode_prompt`: the caption in Qwen3-VL's user turn, the outputs of
  decoder layers 0, 3, ..., 33 and 35 stacked per token with the layer index fastest. The empty prompt has no tokens
  at all: the pipeline's image-only unconditional branch.
- **Latents** are the Flux2 VAE's, cut in 2x2 patches in Ideogram's (patch row, patch column, channel) order and
  normalized with Ideogram's own per-channel shift and scale (its `latent_norm.py`, what its pipeline and ai-toolkit
  use), not the VAE's batch-norm statistics of MOSS-Image and FIBO 2.0 (up to 0.4 apart in shift): they are cached
  under their own names (`_ideo4`). diffusers' pipeline and ComfyUI decode with the bn statistics instead.
- **Timesteps** (`timestep_sampling: reference`): Ideogram has not published its training distribution; the reference
  recipe is its documented logit-normal with the resolution-aware mean at the reference pipeline's defaults (mu 0.5,
  std 1). The wizard's character setup uses `logit_normal` instead (see Character setup above).

</details>

<details><summary>Samples</summary>

- **Samples** start as Ideogram's full presets, without a turbo LoRA: V4_DEFAULT_20 (20 steps at guidance 7, the last
  2 at 3; mu 0, std 1.75), V4_QUALITY_48 (48, the last 3 at 3; std 1.5) and V4_TURBO_12 (12, the last at 3; mu 0.5):
  the logit-normal schedule with the resolution-aware mean, checked against diffusers' and Ideogram's own.
  - Community reports say ostris' TurboTime LoRA (8 steps, CFG 1, no guidance pass) at CFG 1 wrecks character LoRAs,
    so a new setup (the Train tab after picking Ideogram 4, and the wizard) has *Turbo LoRA* on none; pick the model's
    own to use it. A config saved earlier keeps its own Turbo LoRA setting.
  - Ideogram's guidance g * cond + (1 - g) * uncond is this trainer's CFG g.
  - The trainer has no unconditional model: the guidance pass runs the image alone (the empty negative) on the model
    you train, so samples are close to, not the same as, the official pipeline's, and community reports say they can
    look distorted while the LoRA is fine.
  - **Guidance LoRA** (`guidance_lora`, since 5.30.0, as ai-toolkit samples; since 5.31.0 picking Ideogram 4 on the page sets it to `auto`,
    while a saved config keeps what it has, and none when it does not name the setting): `auto` downloads ostris'
    [unconditional LoRA](https://huggingface.co/ostris/ideogram_4_unconditional_lora) (rank 16, 109 MB, Ideogram's
    non-commercial licence) and switches it on in that pass alone, never in the pass with the prompt or in training. It
    brings the trained model closer to Ideogram's unconditional one there. A path takes a file of your own.
    - It is an approximation. On eight layers compared (published fp8 weights), its change points the same way as the
      real difference between Ideogram's two models (cosine 0.15 to 0.62, where a rank-16 file could reach 0.22 to
      0.64), but it holds only part of that difference.
    - It changes samples and likeness scores: do not compare the scores of a run with it and one without.
    - The likeness reward stage renders its own pictures without it.
    - On a GPU (27 Dec 2026, the base model, 6 prompts, 2 seeds, 20 steps, CFG 7), next to Ideogram's own unconditional
      model: the pictures came closer to that model's in 8 of 10 pairs (the sixth prompt gave the safety card in all
      versions), and the guidance pass's error fell to about 57% over the first 12 steps. A picture took 18.9 s
      instead of 17.5 s on an RTX 4090. Not tried with a trained LoRA.
  - **Write sample prompts as full JSON captions.** On the base model every plain sentence tried, a mountain lake too,
    gave a grey *Image blocked by safety filter* card, also with Ideogram's own unconditional model. The same prompts
    with style, background and elements filled in gave pictures, except one illustration; a few had garbled words of
    that message across them.
  - Judge final checkpoints in ComfyUI with the LoRA on both the conditional and the unconditional model (main 1.0,
    unconditional about 0.2-0.5).

</details>

<details><summary>LoRA targets, export, and using the LoRA in diffusers</summary>

- **LoRA targets**: q, k and v are one fused layer (`attention.qkv`, as in the checkpoint, ComfyUI and ai-toolkit), so
  any of the three trains it; `o`, `ffn_up_gate` (`feed_forward.w1` / `w3`) and `ffn_down` (`w2`) as usual. `adaln`
  adds the per-block modulation (ai-toolkit's Ideogram LoRAs train it), `text_in` the text projection
  (`llm_cond_proj`) and `embed` the image / timestep projections and the final layer.
- **Export** keeps the checkpoint's module names, `diffusion_model.layers.<n>.attention.qkv.lora_down.weight` (and
  `lora_up`, `alpha`), the layout ai-toolkit saves.
  - ComfyUI has no Ideogram 4 key mapping, so this is the layout it loads: a *LoraLoaderModelOnly* on the conditional
    model (`ideogram4_*`); community reports apply the same file to the unconditional model
    (`ideogram4_unconditional_*`) too, at about 0.2-0.5 against 1.0 on the conditional one. diffusers' Ideogram 4
    loader converts it (q / k / v split, alpha folded) when the LoRA holds only block layers (the default targets and
    `adaln`).
  - Sampling-only LoRAs may also be in diffusers' layout (`attention.to_q/to_k/to_v/to_out.0`).

```python
from diffusers import Ideogram4Pipeline  # needs peft for load_lora_weights
pipe = Ideogram4Pipeline.from_pretrained("ideogram-ai/ideogram-4-nf4", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")
image = pipe(json_caption, num_inference_steps=20, guidance_schedule=[7.0] * 18 + [3.0] * 2, std=1.75).images[0]
```

</details>

<details><summary>What was verified without weights</summary>

Verified without weights: `tests/test_ideogram4.py` checks:

- the port against diffusers' `Ideogram4Transformer2DModel` (tiny random weights: each sample of a padded batch alone
  and the pipeline's left-padded batch, and the image-only unconditional sequence)
- the release's per-row fp8 and diffusers' nf4 layouts and Comfy-Org's int8 / fp8_scaled ones on synthetic tensors
  with the real key names
- the text features against diffusers' `encode_prompt` (a tiny Qwen3-VL, with the real tokenizer when one is found)
- an exported LoRA through diffusers' Ideogram 4 converter merged into its weights
- ai-toolkit and diffusers layout sampling LoRAs
- the schedules
- the caption wrapper against the verifier's rules (it agrees with Ideogram's own `CaptionVerifier` on 25 of 25 cases)

Not measured yet: a training run on a GPU.

</details>

## MiniMax H3

RulZ AI Trainer trains **one-frame (image) LoRAs** for
[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), MiniMax's open-weight video + audio model
(released 3 August 2026): the 33B dense single-stream H3-Omni-Transformer (50 blocks, about 13B of its parameters in
the AdaLN branches), Qwen3-VL-32B read after its 50th layer, a 16x / 4x video VAE with 24 channels (f16t4d24) and a
stereo audio VAE.

Your pictures train as one-frame videos, the way [musubi-tuner](https://github.com/kohya-ss/musubi-tuner)'s one-frame
mode does (`--task t2va --one_frame --video_only`, its `docs/minimax_h3_1f.md`), so a character or style LoRA trained
on stills loads into H3 video generation in ComfyUI, diffusers or musubi-tuner.

**Experimental**: musubi-tuner calls one-frame training outside the released training distribution, and how a stills
LoRA carries into motion is not established. Pick **MiniMax-H3-FL2VA** (the text / first-last-frame checkpoint the
released T2VA path uses).

*MiniMax-H3-Ref2VA* (the reference-to-video checkpoint) is listed as not for training: this trainer makes text-only
LoRAs, and diffusers notes that a LoRA for one H3 checkpoint degrades the other.

**Video clips** train too (`train_frames`, 17n + 5 frames), and samples and probes can be clips (`sample_frames`,
`probe_frames`): see [Video clip training](#video-clip-training-pan-2-minimax-h3).

**Licence.** The MiniMax H3 Community License Agreement. It excludes the USA, the EU, the UK and South Korea: users
there must apply to MiniMax for a licence first ([application form](https://platform.minimax.io/h3-license); see the
model card's license Q&A). Elsewhere a LoRA (a model derivative) may be shared with a copy of the agreement and the
NOTICE file it prescribes. Only the distilled H3-Base weights are open.

<details><summary>Which layers photos train</summary>

**Stills-only runs train blocks 20-49** (since 3.24.0): with no video clips and `lora_blocks` empty, the LoRA leaves
blocks 0-19 out. Several trainers found that a LoRA trained on photos over all 50 blocks cut H3's motion by about
half, and that leaving out the first 20 kept it (Fizgig does the same for photos).

Set `lora_blocks: all` to train every block. A resumed run (`resume_from`, `resume_state`) and a race keep the layout
they have: before 4.47.0 a resume with `lora_blocks` still empty made all 50 blocks, so a training state refused to
load (the out-of-memory restart included) and a `resume_from` trained new layers in blocks 0-19.

Runs with clips train every block as before.

**Feed-forward-only photos** (since 3.32.0). adamanthy's recipe from musubi-tuner trains photos on the feed-forward
layers only (`include_patterns blocks.N.mlp.(fc1|fc2)`): the attention, which carries motion, is left alone, on every
block. Here that is `lora_targets: [ffn_up_gate, ffn_down]` with `lora_blocks: all`, which the *Photos only* training
data preset sets.

With a mixed dataset, `still_lora_targets` does his mixed recipe: see
[Mixed datasets](#mixed-datasets-photos-and-clips).

</details>

<details><summary>How the model is built here, and what is not verified</summary>

What is modeled on evidence, and what is not:

- **The transformer** is a port of diffusers' `MiniMaxH3Transformer3DModel` with the original checkpoint's module
  names (`blocks.N.attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`, `adaln_proj.linear`; the token refiner
  likewise), so Comfy-Org's files load as they are and every published H3 LoRA and training adapter fits it.
  - One packed sequence per picture, `[text | 4 audio rows | one video latent frame]`, laid out as diffusers' own
    pipeline builds it (its `build_packed_sequence`, checked bit for bit): RoPE over (t, h, w) with the media clock at
    the caption's length, one 1x2x2-patched latent frame (32 px buckets, 96 channels per token) and the 2 audio latent
    frames per stereo channel a single frame needs (musubi-tuner, ComfyUI).
  - Positions are per sample: a padded batch predicts what each picture predicts alone. Verified against diffusers on
    a tiny random config (fp32: 1.5e-7 on outputs of 0.5).
- **Timesteps.** H3 draws one base time and derives the video and audio sigmas with their own shifts, 12 and 3 (the
  released schedulers, ComfyUI's `MiniMaxH3SigmaShift`, musubi-tuner's training).
  - `timestep_sampling: reference` draws that base time uniformly and trains the shift-12 video sigma; the audio sigma
    follows inside the model in closed form. The model reads t = 1 - sigma and predicts the data-ward velocity; the
    port returns the trainer's noise-ward one.
  - For a still the loss is on the video only; clips in real time with sound, and sound recordings, train the audio
    too (see [Video clip training](#video-clip-training-pan-2-minimax-h3)).
- **The silent audio.** A still has no sound: the 4 audio rows are the audio VAE's posterior mode of a zero waveform
  (normalized; musubi-tuner encodes it the same way, as zeros are not an all-zero latent), noised to the audio sigma,
  never in the loss (`--video_only`).
  - The audio VAE (Comfy-Org's 0.6 GB file, found next to the video VAE or downloaded) is used once on the CPU; the
    latent is cached in `models/` and the VAE dropped. musubi-tuner's docs recommend captions that state the silence
    (e.g. a "sound:" field describing a silent still).
- **AdaLN.** Comfy-Org's *pruned* files replace the time embedder and the 13B AdaLN weights by an fp32 table of the
  time-embedding curve (1025 points, 8 wide), interpolated as ComfyUI does; the LoRA's layers (attention, MLP) are the
  full model's, so they train (DiffSynth-Studio trains the same file).
  - Full files (and the diffusers repo) are pruned the same way on load (a rank-8 basis of the curve, musubi-tuner's
    `--prune_adaln`; `RULZ_H3_FULL_ADALN=1` keeps them full, 13B parameters more).
  - How much the pruning changes the result is musubi-tuner's measurement (at parity with the published pruned files),
    not RulZ AI Trainer's.
- **Text features** follow diffusers' `MiniMaxH3TextEncoderStep` for a T2VA prompt: the caption verbatim, no chat
  template, no special tokens (an empty caption is a single space), the state after decoder layer 50 before any norm.
  - H3's own tokenizer is required (it adds `<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`); it is downloaded from
    MiniMaxAI/MiniMax-H3 (11 MB).
  - The NVFP4-AWQ encoder's block-scale layout and its `pre_quant_scale` (multiplied into the inputs of `o_proj` and
    `down_proj`) were checked on the released file: layer 0's `o_proj` read this way matches the int8 file's at cosine
    0.995 (0.85 with the other scale layout).
- **The VAE.** Comfy-Org's video VAE file (the original MiniMax layout) is converted to diffusers'
  `AutoencoderKLMiniMaxH3`; a picture encodes as one frame through the spatial encoder alone (posterior mode).
  - A single latent decodes badly on its own, so previews decode it as a 5-latent clip of copies and keep the first
    real frame, ComfyUI's still path. The Sol VAE and the int8 VAE are not read (for a still the Sol decoder decodes
    as the stock one does in ComfyUI).
- **Not verified without the weights** (written before the first real runs): everything numeric about memory, speed
  and quality below; the turbo LoRA on single frames. A real training run on stills plus clips is in
  [Video clip training](#video-clip-training-pan-2-minimax-h3); a long run on stills alone has not been made.

</details>

<details><summary>Files</summary>

**Files.** `model_source: files` downloads from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
(sizes from the Hub): the diffusion model as `pruned_int8_convrot` (21.0 GB; the WebUI and the wizard pick it for H3),
`pruned_bf16` (40.2 GB), `int8_convrot` (34.0 GB) or `bf16` (66.3 GB).

The text encoder comes as `int8_convrot` (27.1 GB), `nvfp4_awq` (15.7 GB) or `bf16` (51.5 GB), all cut to the 50
layers H3 reads; the video VAE (5.2 GB) and the audio VAE (0.6 GB).

`pruned_fp8_scaled` reads too (dequantized), and so do the `w6a8` files when you set one yourself: ComfyUI's 6-bit
weights are decoded on read to the int8 ConvRot weights they stand for, so they take int8's memory (the reader is
[MiniMax-H3-Image's](#minimax-h3-image); not tried on a real w6a8 file).

**FastH3 is refused.** FastVideo's few-step H3 models with video sparse attention (FastH3 8-Step V2, Trim, Omni, the VSA
4-step preview) are H3 with an extra layer in every block, `attn.to_gate_compress`, which this trainer does not run.

A run that names such a file or folder as the model or the sampling model is refused at Start with that reason, also
with `model_arch: auto` (before, it ended in a list of unexpected keys after the captions and pictures were cached and
the whole file was read).

A repo id is only recognized once it is downloaded: the model before the dataset is read, the sampling model when it is
loaded. Train on MiniMax H3 itself and load the LoRA on FastH3 in ComfyUI: by its file header FastH3 8-Step V2 keeps
H3's layer names and sizes.

How well a LoRA carries over has not been measured. The dense 4-step preview has H3's own layers, so it is not
recognized and not refused; training on it was not tried.

A bf16 source is quantized layer by layer as it is read (`transformer_quant: auto`: int8 for about 30 GB of GPUs, else
nvfp4), so the bf16 model never sits in RAM whole.

`model_source: hf` downloads only what it reads of the 498 GB repo (the FL2VA `transformer/` or Ref2VA
`transformer_ref/` (66 GB), the text encoder's shards with layers 0-49, the tokenizer and the two VAEs).

</details>

**Memory** (estimates from the file sizes, not measured): nothing fits one 16 GB card whole. Realistic setups:

| Setup | How |
|---|---|
| two 16 GB cards | `multi_gpu: model_split`, pruned int8: about 10.5 GB of weights per card |
| one 16 GB card | pruned int8 with `block_swap` (the wizard suggests 27 of the 50 blocks: 10.4 GB pinned in system RAM, streamed every step), 64 GB of RAM advised |
| one 16 GB card, no swap | `pruned_bf16` with `transformer_quant: nvfp4`: about 12.5 GB of weights (native FP4 matmuls on RTX 50; dequantized on older cards) |

The text encoder only runs while the captions are cached, then unloads: `text_encoder_device: auto` spreads the int8
file over two cards, or keeps what does not fit a single card in system RAM (NVFP4 on one card). CPU encoding works
too (`text_encoder_device: cpu`), slowly.

<details><summary>Training adapter</summary>

**Training adapter** (`training_adapter: auto`, the default). The released H3 is CFG-distilled; musubi-tuner found
one-frame LoRAs trained on the plain flow loss break up within about 50 steps.

Since 3.15.0 `auto` downloads ostris' v3 adapter for the base you train from
[ostris/minimax_h3_training_adapter](https://huggingface.co/ostris/minimax_h3_training_adapter):
`minimax_h3_training_adapter_v3.safetensors` on FL2VA, `minimax_h3_ref2va_training_adapter_v3.safetensors` on Ref2VA
(`MiniMaxAI/MiniMax-H3#ref2va`), rank 32, 0.31 GB each, the same 208 modules as the others.

Fizgig 9.7.0 made these its only H3 adapters. It is on while your LoRA trains, off for samples and probes, and never
saved into your file (the Qwen-Image 2.1 mechanism). Since 4.89.0 a full fine-tune keeps it on too, as Fizgig does
(never in the saved changes or the extracted LoRA; not measured on a fine-tune here).

Before 3.15.0 `auto` used circlestone-labs'
[MiniMax-H3-Image-Training-Adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Training-Adapter) (rank
64, 0.62 GB, made for image-only training on FL2VA, on both bases), the first of the three adapters musubi-tuner
tested; it still works as a path (`training_adapter`). circlestone-labs advises against a guidance-preservation loss
on top of it (this trainer has none).

Neither adapter's quality has been compared here, and the v3 files have not yet trained a run here.

</details>

<details><summary>Recipe</summary>

**Recipe** (what the setup wizard suggests): rank 16 (musubi-tuner's examples; DiffSynth-Studio's use 32), alpha =
rank, learning rate 1e-4 (both), `adamw8bit`, gradient checkpointing, `timestep_sampling: reference`, 1 MP buckets on
the 32 px grid (H3's own canvas is 768 x 1344), EMA 0.98 (the trainer's default), the default targets (`qkv_proj`,
`out_proj`, `fc1`, `fc2` in the 50 blocks: musubi-tuner's and DiffSynth-Studio's; q, k or v selects the fused
`qkv_proj` whole; `token_refiner` adds the text refiner).

Batch size 1 (musubi-tuner's H3 rule; larger batches pad the captions here). For a style the wizard suggests rank 32
with CAME at 5e-5 (CAME has not run on a real model in RulZ AI Trainer yet).

</details>

<details><summary>Samples</summary>

**Samples** render on the plain model (the adapter off) with lightx2v's FL2VA Turbo 8-step v1.0 LoRA (Comfy-Org's
ComfyUI-layout file, 2.0 GB): 8 steps at CFG 1 on the base schedule (it was distilled at shifts 12 / 3, its model
card); its keys map onto the port's names (checked against the file's header), but it was distilled on video and is
not checked on stills. Without it, 30 steps at CFG 1 (H3 is guidance-distilled).

The schedule is the released scheduler's (`linspace(1, 0, steps + 1)` through shift 12); the audio rows are denoised
alongside, as in joint generation. For a still they are not decoded; a clip sample is also saved with its sound, as an
MP4 beside the animated WebP. Sample sizes are rounded down to multiples of 32.

</details>

<details><summary>Export, and using the LoRA in diffusers</summary>

**Export**: `diffusion_model.blocks.<n>.attn.qkv_proj.lora_A.weight` / `lora_B.weight`, no alpha (alpha = rank; a
different alpha is folded into lora_B).

That is the layout ai-toolkit and diffusion-pipe write for H3 and the training adapters use; ComfyUI's Load LoRA reads
it (its MiniMax H3 key map and `lora_A/B` support), musubi-tuner reads it (alpha = rank), and diffusers'
`MiniMaxH3LoraLoaderMixin` converts it (checked in the tests: the converted LoRA merged into diffusers' model predicts
what the trainer's LoRA does).

```python
from diffusers import ModularPipeline  # MiniMax H3 is a modular pipeline (diffusers 0.40+)
pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3")
pipe.load_components(dtype=torch.bfloat16)
pipe.load_lora_weights("output/<job>/<job>.safetensors")
```

</details>

<details><summary>What the tests check</summary>

Tests: `tests/test_h3.py` (weight-free) checks:

- the port against `MiniMaxH3Transformer3DModel` on the pipeline's own one-frame layout (a padded batch against each
  sample alone, the audio rows and the placeholder)
- the pruned-table and load-time-pruned AdaLN paths
- the layouts against diffusers' own checkpoint and LoRA converters and against the released files' headers
  (`tests/fixtures/minimax_h3_headers.json`: names, dtypes and shapes only)
- the VAE and audio-VAE conversions
- the text encoder's layer-50 state with AWQ scales
- the LoRA export and the adapter / turbo layouts
- the sampler against the released `MiniMaxH3Scheduler` pair
- detection, caches, buckets and downloads

</details>

## P-H3-Image

RulZ AI Trainer trains **text-to-image LoRAs** for [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image):
PrunaAI's fine-tune of MiniMax H3 for stills, which renders in 8 steps with no guidance (released November 2026). It
is H3's 33B transformer (with Pruna's LoRA merged in), a Qwen3-VL-4B text encoder with a learned text connector, and a
VAE that decodes one frame.

Pick the **P-H3-Image** preset. Experimental: nothing has been measured on it yet, and edit training (P-H3's image
editing with up to 8 input pictures) is not supported here, only text-to-image.

**Licence.** The MiniMax H3 Community License Agreement (the Qwen parts: Apache 2.0). It excludes the USA, the EU, the
UK and South Korea unless you hold a licence from MiniMax, and products built on it must show "Powered by MiniMax H3".

**Recipe** (what the setup wizard suggests): H3's (rank 16, 32 for styles, alpha = rank, learning rate 1e-4,
`timestep_sampling: reference`, 1 MP buckets on the 32 px grid, the default `qkv_proj` / `out_proj` / `fc1` / `fc2`
targets), with the int8 files, the adapter on, and samples and probes at 8 steps, CFG 1.

**Export**: H3's layout (`diffusion_model.blocks.<n>.attn.qkv_proj.lora_A/B`, alpha = rank), which ComfyUI's Load LoRA
reads on PrunaAI's P-H3-Image files.

<details><summary>What differs from MiniMax H3</summary>

**What differs from MiniMax H3** (`rulztrainer/ph3/`; checked against diffusers' `p_h3_image` modular pipeline and
ai-toolkit's `p_h3_image.py`):

- **The transformer** is H3's port as it is (`rulztrainer/h3/model.py`). PrunaAI's files are pruned like Comfy-Org's
  H3 files, with a wider AdaLN curve table ([4097, 16] where H3's is [1025, 8]), which the port reads from the file.
  - The diffusers `transformer/` (full AdaLN) is pruned on load to rank 16.
  - Two settings differ: the audio rows run at the video sigma (both of P-H3's schedulers sample the same sigmas, no
    shift-3 remap), and the audio placeholder is noised zeros (P-H3 ships no audio VAE; ai-toolkit trains on zeros
    too).
- **Text features** follow diffusers' `PH3ImageTextEncoderStep`: the caption verbatim (no chat template, no special
  tokens) through Qwen3-VL-4B; the connector concatenates `hidden_states[13, 19, 25, 31, 36]` (the last is the final
  normed state), standardizes, projects to 5120, rescales, and replaces token 0 by its sink embedding. The connector
  stays fp32. The tokenizer comes from PrunaAI/P-H3-Image's `tokenizer/` (11 MB).
- **The VAE** is H3's encoder with a single-frame ViT decoder (`patch_size_t` 1, one fixed rotary time coordinate, no
  mask token). It is built on the H3 classes diffusers 0.40+ ships, with the decoder swapped, so no newer diffusers is
  needed. A latent decodes straight to one image.
- **Sampling** uses the checkpoint's own 8-sigma grid (1.0, 0.985, 0.968, 0.952, 0.925, 0.882, 0.810, 0.529, 0) at CFG
  1; other step counts fall back to H3's shift-12 grid. No turbo LoRA: the model is already the 8-step one. It is
  tuned for 4-8 MP output: 1 MP previews show more artifacts in faces, hands and small details than full-size images.

</details>

<details><summary>Files and memory</summary>

**Files.** `model_source: files` downloads from
[PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy): the transformer as `int8_convrot` (21.2
GB, the default) or `bf16` (40.5 GB), the text encoder with its connector as `int8_convrot` (5.1 GB) or `bf16` (9.1
GB), and the VAE (5.6 GB; its int8 file loads too, dequantized).

The `w4a8` file reads when you set it yourself (decoded on read to int8 weights, as
[MiniMax-H3-Image's](#minimax-h3-image); not tried on PrunaAI's file). The Hugging Face source (`model_source: hf`)
fetches PrunaAI/P-H3-Image without its 19 GB prompt upsampler.

Memory is as for MiniMax H3 (the same 21 GB transformer): two 16 GB cards in `model_split`, or one with `block_swap`;
the text encoder fits one card while the captions cache.

</details>

<details><summary>Training adapter</summary>

**Training adapter** (`training_adapter: auto`, the default):
[ostris/minimax_h3_training_adapter](https://huggingface.co/ostris/minimax_h3_training_adapter)
`p_h3_image_training_adapter_v1.safetensors` (rank 16, 0.16 GB, `diffusion_model.*.lora_A/B`, no alpha), the adapter
ai-toolkit trains P-H3-Image with by default.

The model is step- and guidance-distilled, so a LoRA trained on it bare drifts. The adapter is on while your LoRA
trains, off for samples and probes, and never saved into your file. Since 4.92.0 a full fine-tune keeps it on too, as
on the other H3 models (Fizgig has no P-H3-Image to compare with).

Quality with it has not been evaluated here.

</details>

<details><summary>What the tests check</summary>

Tests: `tests/test_ph3.py` (weight-free) checks:

- the released files' headers against the port (`tests/fixtures/p_h3_image_headers.json`: names, dtypes and shapes
  only: transformer, text encoder and connector, VAE, training adapter)
- the connector and prompt encoding against diffusers' math (a padded batch against each prompt alone)
- the single-frame decoder against diffusers' `PH3ImageViTDecoder` forward (fp32 exact, bf16 close)
- the audio stream at the video sigma
- the 8-step sampler
- the adapter in its published layout
- detection, downloads, caches and the wizard

</details>

## MiniMax-H3-Image

RulZ AI Trainer trains **text-to-image LoRAs** for
[MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), MiniMax's own image model (released 3
November 2026): the H3 transformer (33B, 50 blocks) without its audio stream, distilled to render in 6 steps with no
guidance, at 4 to 20 megapixels.

It keeps H3's Qwen3-VL-32B text encoder unchanged and has its own image VAE (16x, 24 channels; a token is a 2x2 patch,
32 x 32 px). Pick the **MiniMax-H3-Image** preset. Experimental; edit training (its image editing with up to 16
reference pictures) is not supported here, only text-to-image.

**Licence.** The MiniMax-H3-Image Community License Agreement, which is not H3's. It excludes the USA, the EU, the UK
and South Korea unless MiniMax authorizes the use ([application form](https://platform.minimax.io/license)), and it
requires the same separate authorization above 1 million USD of annual revenue or to offer the model as a hosted
service.

A LoRA is a Model Derivative: share it with a copy of the agreement and the NOTICE file it prescribes. Model outputs
may not be used to train other AI models.

**Memory** is as for [MiniMax H3](#minimax-h3) (the same 21 GB transformer, less the audio projections): two 16 GB
cards in `multi_gpu: model_split`, one 16 GB card with `block_swap`, or one 24-32 GB card whole.

**Recipe** (what the setup wizard suggests): H3's (rank 16, 32 for styles, alpha = rank, learning rate 1e-4,
`adamw8bit`, the default `qkv_proj` / `out_proj` / `fc1` / `fc2` targets), `timestep_sampling: reference`, the
training adapter on (`auto`), 1 MP buckets on the 32 px grid, and samples and probes at 6 steps, CFG 1.

For a style the wizard now pairs rank 32 with CAME at 5e-5 (CAME has not run on a real model in RulZ AI Trainer yet).
Rank 16 with alpha 16, the adapter and the 6 training sigmas are ai-toolkit's defaults for the model; the rest are
starting values taken from the siblings. None of it is measured here.

**Export**: H3's layout (`diffusion_model.blocks.<n>.attn.qkv_proj.lora_A/B`, alpha = rank), which ComfyUI's Load LoRA
reads on the MiniMax-H3-Image files. The output heads are never a LoRA target.

**In ComfyUI the LoRA can look weaker than in the trainer's samples.** ComfyUI's default loading (dynamic VRAM) adds a
LoRA to each weight in the weight's own dtype, and in bf16 the smallest changes round away
([Comfy-Org/ComfyUI#17690](https://github.com/Comfy-Org/ComfyUI/issues/17690), open on 11 November 2026).

Fizgig measured about 15% of its test LoRA lost on this model: the same seed came out cleaner and a little less like
the subject. Start ComfyUI with `--disable-dynamic-vram` to apply the LoRA in full, or raise its strength. Not
reproduced here.

<details><summary>How the model is built here: transformer, output heads, text features, VAE</summary>

**What it is, and how it is checked** (`rulztrainer/h3image/`, the transformer in `rulztrainer/h3/model.py`; read from
diffusers' `minimax_h3_image` modular pipeline, ComfyUI's `MiniMaxH3ImageModel` and the released files):

- **The transformer** is H3's port with `audio_latents_dim=None`: one packed sequence `[text | image]`, the image one
  frame at rotary time = the caption's length, text and image rows at the one time t = 1 - sigma (diffusers'
  `build_image_packed_sequence` for a text-to-image request).
  - H3's module names, so Comfy-Org's files load as they are and LoRAs use H3's layout. Verified against diffusers'
    `MiniMaxH3ImageTransformer2DModel.forward`, written out in the tests on diffusers' own H3 blocks (tiny random
    config, fp32, a padded batch against each sample alone).
- **Six output heads.** The model is step-distilled with one output head per sampling step ("PDD"), on the sigma grid
  1, 0.968, 0.888, 0.75, 0.533, 0.232, 0 (`pdd_config.json`, the Comfy-Org files' metadata, diffusers'
  `sample_sigmas`: the same numbers).
  - The three released layouts hold the same heads, compared on the released bytes: MiniMaxAI's
    `pdd_fused_heads.safetensors` and diffusers' `pdd_proj_out.0-5` are full heads, bit for bit the same; Comfy-Org
    stacks them in `final_layer.video_out` as head 0 followed by each head's difference from head 0.
  - The port holds Comfy-Org's layout. MiniMaxAI's `transformer/` also carries a single `final_layer.video_out` that
    is none of the six; it is not used. A **sampling step** uses the head of its own step (other step counts: the
    step-size-weighted mean of the heads a step spans, ComfyUI's rule).
  - A **training step** uses the head of the grid interval that holds its sigma, ai-toolkit's rule for checkpoints
    with such heads. The heads are close to each other (each differs from head 0 by about 2% of its norm).
- **What ai-toolkit does that this trainer does not**: edit training (reference images, labelled `Picture 1: ` and so
  on in the text encoder's input, kept at their own size with the short edge between 1024 and 2048 px), a 4096-token
  caption cap, and LoRA layers on the token refiner by default (here an optional target).
- **Text features** are MiniMax H3's, byte for byte the same tokenizer (the Hub's blob ids agree) and the same recipe:
  the caption verbatim, no chat template, the state after decoder layer 50 (diffusers'
  `MiniMaxH3ImageTextEncoderStep`).
- **The VAE** encodes with H3's video encoder run over one frame (Comfy-Org's image and video VAE files hold the same
  encoder weights, compared on four tensors, and the same latent statistics) and decodes with its own 2D ViT (24
  blocks at width 1024, rotary positions over height and width only), one 16 x 16 pixel block per latent cell, in 256
  px tiles blended over their overlaps as released.
  - It is built on the H3 classes diffusers 0.40+ ships, with the decoder swapped, so no newer diffusers is needed.
    The decoder is checked against diffusers' `MiniMaxH3ImageViTDecoder2d.forward`, written out in the tests (fp32
    exact, tiles included).

</details>

<details><summary>Timesteps and the clean-end share</summary>

- **Timesteps.** MiniMax has not published how the model was trained.
  - `timestep_sampling: reference` is ai-toolkit's rule for the model (its `fixed_train_sigmas`, commit 5b1670a of 10
    November 2026) since v3.7.0: a step trains at one of the 6 sigmas the model samples at (1, 0.968, 0.888, 0.75,
    0.533, 0.232), picked evenly, through that sigma's own head.
  - Each head was distilled at its one sigma, so nothing trains in between.
  - The sigmas are used as drawn: `timestep_shift`, `sigma_min` / `sigma_max` and `timestep_buckets` do not move them
    (the log says so), and they are not rounded to the 1000-step grid, where 0.968, 0.888 and 0.533 would land above
    their grid points and train the head before.
  - Before v3.7.0 `reference` drew a position anywhere along the grid, so a head also trained on sigmas between its
    step and the next. The other samplers (logit-normal and so on) still work as for any model and still do that; the
    log warns when one is set, unless the undistill adapter is on (see *Training adapter* below).
- **Clean-end share** (v3.11.0, `clean_share`, off by default; Fizgig's MiniMax-H3-Image presets use `40`). On this
  model it is the share of steps at the last level, 0.232 (the only one below 0.5: the nearly finished picture, where
  skin, eyes and fine detail are made); the other five levels share the rest evenly.
  - `40` gives 40% there and 12% on each of the others, against about 17% each without it. The levels stay the exact
    six, and every `clean_share` schedule works as on any model (`11:7:40:8:3` and so on). Fizgig says a higher share
    gives more detail and likeness, a lower one more layout and composition.
  - Without `clean_share` the draw is ai-toolkit's even one, also with the likeness curriculum's timestep shift.
    **Measured once** (11 November 2026, a race of `""` against `"40"`, 1000 steps each, one character set, one seed,
    4 probe seeds): a tie.
  - Smoothed combined likeness 28.5 even and 29.3 at 40% at step 1000 (they swapped the lead from round to round,
    within the 5 points runs differ by luck); 40% scored the face about 1 point higher and the body about 4 points
    lower, and the probes of the two looked nearly the same.

</details>

<details><summary>Likeness optimization (Fizgig's preset)</summary>

- **Likeness optimization** (Fizgig 9.7.0's MiniMax-H3-Image Standard preset, 12 November 2026; the Train tab's *H3
  Image likeness* button, since 3.15.0). The clean-end share changes by epoch:
  `clean_share: "16.67,75,33.33,75,50,75"`, the even share (1 in 6) in epoch 1, then 75%, 33%, 75%, 50%, 75%, and 75%
  after epoch 6 (the low share climbs to 50 on the odd epochs, alternating with 75).
  - With it Fizgig trains on Automagic 4 (`automagic5` here: RulZ AI Trainer removed Automagic 4 in 4.159.0) at
    `learning_rate: 2.5e-4` with `automagic_max_lr: 2.5e-4` (the rate never climbs above where it starts), at
    `resolutions: [0.25]`, for 30 epochs; a run peaked around epoch 15.
  - The button sets all of these except the steps (30 epochs is 30 times the pictures in an epoch).
  - Fizgig reports its best likeness on three people's sets with it: the face shape came earliest and the backgrounds
    stayed clean; Automagic 4 at its ceiling beat Automagic 3 and Muon most on a set with few headshots, and 0.5 MP
    did not hold up against 0.25 MP.
  - **Not measured here yet**: the race above (1 MP, AdamW) is the only H3 Image comparison RulZ AI Trainer has.

</details>

<details><summary>Training adapter</summary>

- **Training adapter.** The model is step- and guidance-distilled, so `training_adapter: auto` downloads, since
  4.93.0, Fizgig's
  [Fizgig-MiniMax-H3-Image-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter)
  (`fizgig_minimax_h3_image_training_adapter.safetensors`, rank 16, alpha 16, 0.15 GB, kohya names, on the 200 block
  layers).
  - Fizgig trained it on 7.6k photos plus 1k of the model's own 6-step renders; in Fizgig's check (by eye) a 16-epoch
    LoRA on a 53-photo set drew caricatures without it, and photographic skin and a clear likeness with it. Its 200
    layers are the same layers, with the same shapes, as ostris' adapter's block layers (checked on both files'
    headers, 10 December 2026); it has not yet been loaded on the real model here.
  - Before 4.93.0 `auto` downloaded ostris'
    [minimax_h3_training_adapter](https://huggingface.co/ostris/minimax_h3_training_adapter)
    `minimax_h3_image_training_adapter_v1.safetensors` (rank 16, 0.16 GB, `diffusion_model.*.lora_A/B`, no alpha, on
    the 200 block layers and the 8 token-refiner layers), the adapter ai-toolkit trains MiniMax-H3-Image with by
    default (since v3.7.0; before, none existed).
  - It matched all 208 of its modules on the real model (11 November 2026) and still works as a path. The two have not
    been compared here. The adapter is on while the LoRA trains and off for samples and probes, and never saved.
  - Since 4.92.0 a full fine-tune keeps it on too, as Fizgig fine-tunes this model. circlestone-labs'
    *MiniMax-H3-Image-Training-Adapter* (`minimax_h3_image_training_adapter.safetensors`, no version in the name) is
    an image adapter for H3 itself, despite its name, and is refused here.
- **Undistill adapter** (optional, by path; `auto` stays Fizgig's). circlestone-labs'
  [MiniMax-H3-Image-Undistill-Lora](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Undistill-Lora)
  (`minimax_h3_image_undistill_lora.safetensors`, rank 64, 0.62 GB) was trained with continuous noise levels, so that
  the model's 6 heads take any noise level and not only their own. diffusion-pipe trains MiniMax-H3-Image with it.
  - To use it, download the file, set `training_adapter` to its path, and train with `timestep_sampling: logit_normal`
    (mean 0, std 1: the defaults), `timestep_shift: 1` and `resolutions` of 1 MP or more, which are diffusion-pipe's
    values. The wizard suggests these once the file is set.
  - A step trains through the head whose interval holds its noise level, between one sampling step and the next. This is
    how the trainer always picked the head; it is ComfyUI's rule, and diffusion-pipe's.
  - The log tells the adapter by "undistill" in the file name: it drops the warning about noise levels between the
    steps, and warns when `timestep_sampling` is still `reference`, which trains the 6 levels only.
  - Checked without a GPU: its 208 layers are the ones ostris' adapter has, with this model's shapes and no alpha (from
    the file's header, 26 December 2026), and the training pass is tested on a tiny model. It has not been loaded on the
    real model here, nor compared with Fizgig's adapter. Its model card gives no numbers.

</details>

<details><summary>Resolution</summary>

- **Resolution.** The model is made for 4 to 20 MP; MiniMax's pipeline renders anything smaller on a 4 MP canvas and
  scales it down. Here training, samples and probes run at the sizes you set.
  - Picking the model starts samples at 16 MP (`sample_mp: 16`, 4096 x 4096) and probes at 2048 px
    (`probe_size: 2048`), both saved at half the width and height (`sample_downscale: 2`), because community reports
    say it renders badly at 1 MP (not measured here).
  - 1 MP training is 1024 image tokens a step; 4 MP is 4096, the cost of 1 MP on a model with 16 px tokens. Keep the
    sample resolution at 4 MP or more to judge a LoRA at the model's real quality.
  - The VAE also keeps less of a small picture: on three 768 x 1152 portraits of a generated character, encoding and
    decoding gave 28.8 to 36.6 dB (mean 32.5) at their own size, with fine facial detail visibly redrawn, and 35.6 to
    40.4 dB (mean 38.0) when the same photos were encoded at twice the size and scaled back.
  - Whether training above 1 MP gives a better LoRA has not been measured, but a LoRA trained at 1 MP holds up at the
    model's own sizes (11 November 2026: the two 1000-step LoRAs of the race below, rendered at 1, 2 and 4 MP with the
    probe prompts and seeds, each size scored against the base model at that size): same person at every size, sharper
    skin and eyes at 4 MP, combined likeness 34-35 at 1 MP, 33 at 2 MP and 37-40 at 4 MP.
  - A 6-step render took 1.6 s at 1 MP, 2.7-3.1 s at 2 MP and 6-6.7 s at 4 MP on one RTX 5090 (int8, 22 GB).

</details>

<details><summary>Run on the real weights (11 November 2026)</summary>

- **Run on the real weights** (11 November 2026, one RTX 5090, int8 transformer, nvfp4 text encoder, ostris' adapter,
  rank 16, 1 MP, `timestep_sampling: reference`): the step-0 samples and probes at 6 steps are clean, photographic and
  follow their prompts, so the port, the per-step heads, the text encoder and the VAE work.
  - A LoRA step took about 0.7 s (26 of 50 blocks keeping their activations, 28.0 of 31 GB). In 1000 steps on one
    character set the face likeness rose steadily, the probes kept their framing, and the loss stayed calm.
  - The VAE round trip above and the w4a8 reader below were checked on the released files on 10 November. Not yet run:
    block swap, the model split over two cards, training above 1 MP.

</details>

<details><summary>Files</summary>

**Files.** `model_source: files` downloads from
[Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) (sizes from the Hub): the transformer
as `int8_convrot` (21.0 GB, the default), `bf16` (40.2 GB) or `w4a8` (12.5 GB), all with the pruned AdaLN table of
Comfy-Org's H3 files, and the image VAE (1.2 GB).

The text encoder is MiniMax H3's file (`int8_convrot` 27.1 GB, `nvfp4_awq` 15.7 GB or `bf16` 51.5 GB), the same bytes
in both of Comfy-Org's repos (the Hub's sha256), so it is fetched from Comfy-Org/MiniMax-H3 and a copy already
downloaded for H3 is used again.

`model_source: hf` downloads what it reads of MiniMaxAI/MiniMax-H3-Image (about 125 GB): `transformer/` in MiniMaxAI's
own layout (per-head interleaved qkv, full AdaLN, pruned on load to rank 8), `pdd_fused_heads.safetensors`,
`pdd_config.json`, the text encoder's first 11 shards (layers 0-49), the tokenizer and `vae/` (since v3.11.2 its
pruned AdaLN keeps the bias in fp32 with the weight; before, the first sample failed with "BFloat16 and Float";
checked on the real folder, nvfp4, 13.7 GB to render at 1 MP).

A folder that holds only diffusers' `transformer_diffusers/` and `vae_diffusers/` loads too.

</details>

<details><summary>Tip: a smoother VAE in ComfyUI</summary>

**Tip: a smoother VAE in ComfyUI.** [ostris/ostris_h3_image_vae](https://huggingface.co/ostris/ostris_h3_image_vae) is
a fine-tune of the H3 Image VAE's decoder only (the encoder is the stock one), which takes the over-sharp edge off
skin, hair and small text.

Put `ostris_h3_image_vae_fp16.safetensors` in `ComfyUI/models/vae/` and pick it in the *Load VAE* node. Because the
encoder is unchanged it works with any H3 Image LoRA, the ones trained here included.

(From Fizgig's H3 Image guide.) In this trainer the same file can be set as `vae_file` (with `model_source: files`):
that one VAE decodes the samples and probes, and encodes the training pictures that are not cached yet, which stays
safe only because the encoder is the stock one.

The loader refuses a file without both an encoder and a decoder. Not tried here: the file has not been run through
this trainer, and probes scored on its smoother decode are not comparable with earlier runs' scores.

</details>

<details><summary>The w4a8 file</summary>

**The w4a8 file** is ComfyUI's 4-bit format (`asym_w4a8_int8`, comfy-kitchen's `AsymW4A8Int8Layout`): each weight a
4-bit index into a 16-level codebook, times an fp8 scale per 16 columns, which ComfyUI rounds onto an int8 grid before
it multiplies. The trainer decodes it to that int8 ConvRot weight as it reads the file.

Nothing is lost against what ComfyUI computes, but the model then takes int8's memory (21 GB, not 12.5): it is a
smaller download, at lower precision than the int8 file.

Checked on the released files: four layers decoded from the w4a8 file match the same layers of the int8 file at cosine
0.997 (a relative error of 7.4%, the 4-bit format's own; with the nibbles swapped the cosine is 0, without the
codebook 0.86).

The same reader takes the 6-bit `w6a8_int8` files of H3 and P-H3-Image's `w4a8`, whose headers declare the same layout
(not tried on those files). **Trained once** (11 November 2026, one RTX PRO 5000 48 GB, the settings of the even run
of the race above, 1000 steps): it works like the int8 file.

Smoothed combined likeness 30.4 at step 1000 (the int8 run: 28.5; face 54.6 / body 39.8 against 52.8 / 43.4), every
probe kept its framing, and the probes show the same person. It held 22.0 GB once loaded, as int8 does, so it does not
let a smaller card train; decoding it at load took about 6 minutes.

</details>

<details><summary>What Fizgig reports for this model</summary>

**What Fizgig reports for this model** (its v9.6.0 to v9.6.2 of 11 November 2026 and its
[guide](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_IMAGE.md); only the clean-end share is built
and measured here, so the rest are things to try, not defaults):

- **More steps on the last noise level.** Its presets put 40% of the steps on the nearly clean level (sigma 0.232),
  where skin, eyes and fine detail are made, and share the rest evenly over the five levels above. It says a higher
  share gives more detail and likeness, a lower one more layout.
  - RulZ AI Trainer draws the six levels evenly (about 17% each, ai-toolkit's rule); since v3.11.0 `clean_share: "40"`
    gives Fizgig's split (see *Clean-end share* above), which tied the even draw in its one race here.
- **Its own training adapter**,
  [ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter)
  (0.15 GB, trained on 7,600 photos and 1,000 of the model's own renders, published for any trainer).
  - Fizgig reports caricatures without an adapter and photographic skin with its own. Since 4.93.0
    `training_adapter: auto` downloads this one (see *Training adapter* above). It has not been compared with ostris'
    adapter here, and has not yet been loaded on the real model.
- **Optimizer and size.** Its presets train on Automagic v3 at 0.5 MP, started at 2.8e-4, which gave its best previews
  (the rate eased down about 20% over the first 400 steps); 2.8e-4 also held at 1 MP in one test run.
- **Memory**, rank 8 on an RTX 5090 with a 2048 x 2048 preview setting the peak: int8 22.7 GB (21.0 to 21.7 GB while
  training at 0.25 to 1 MP), 4-bit NF4 12.8 GB. A compiled int8 run without gradient checkpointing was about 1.5x
  faster on a card of 40 GB or more (23.4 GB at 0.25 MP, 30.6 GB at 1 MP).
- **Samples against ComfyUI.** The int8 file asks for INT8 attention in every block, which ComfyUI uses. Fizgig
  measured its own renders 22 dB (PSNR) from ComfyUI's without it and 27 dB with it, at 2048 px on the same LoRA,
  prompt and seed.
  - RulZ AI Trainer's samples and probes use normal attention unless `sample_int8_attention` is on (see below), so by
    default expect a gap of the first kind between a sample here and the same seed in ComfyUI.
- **Sliders from prompts did not work** on this model for Fizgig (a smile slider moved clothes and light instead): a
  change of prompt rearranges the whole picture.

</details>

<details><summary>What the tests check</summary>

Tests: `tests/test_h3image.py` (weight-free) checks:

- the port against the reference forward on the packed image layout
- the heads in their three layouts and which heads a training or sampling forward uses
- the released files' headers against the port (`tests/fixtures/minimax_h3_image_headers.json`: names, dtypes and
  shapes only: the three diffusion models, both VAE layouts, the heads file, the first and last shard of both folder
  layouts)
- the 4-bit and 6-bit weights against comfy-kitchen's packing
- a single file and both folder layouts loading the same model
- the VAE decoder and its tiling
- the sampler
- the training sigmas and the head each one uses, also between the sampling steps
- the headers of the released training adapters and the undistill adapter against the port
- detection, downloads, caches and the wizard

</details>

## PAN 2

RulZ AI Trainer trains **LoRAs for [IFM/PAN2](https://huggingface.co/IFM/PAN2)**, IFM's 29B video model (44 joint
blocks, 4096 wide; Qwen3.5-9B text encoder; the Wan 2.2 VAE, 16x with 48 channels), **on still images**.

Each image is a one-frame video, which is how IFM's own trainer mixes images into video training
([docs/data.md](https://github.com/ifm-ai/PAN2/blob/main/docs/data.md): images are encoded as one-frame videos and
always train as text-to-video). Pick the **PAN-2** preset. Experimental.

**What it is for.** A character, object or style LoRA you then use for video in ComfyUI. Video clips train too, mixed
with pictures or alone: see [Video clip training](#video-clip-training-pan-2-minimax-h3).

**Not run yet:** int8 on the real weights (only NVFP4 ran), a two-card model split, body probes, longer runs and other
learning rates. Face probes ran in a 200-step check, as clips. One short run is a working start, not a tuned recipe.

**ComfyUI needs PAN 2 support.** The LoRA needs a ComfyUI build with it, such as
<https://github.com/speedyrulz/ComfyUI>: stock ComfyUI does not know the model. Add a standard **Load LoRA** node
(model only) after *Load Diffusion Model*.

Tried with a trained file: the console reports "524 patches attached" for the default targets, one per trained layer,
and no key is left over.

Write the prompt in the structured format there (ComfyUI does not wrap a plain one) and put the trigger word where
your captions had it: in `init_frame_visual_description` and the event descriptions, and as the subject's
`display_name`.

**Licence.** IFM releases the code under Apache-2.0; check the model page for the terms of the weights before sharing
a LoRA or converted files.

<details><summary>Status: what ran on the released weights</summary>

**Status.** Run on the released weights on one RTX 5090 (NVFP4, November 2026):

- **Samples at step 0** are clean pictures that follow the prompt, from the diffusers folder and from the single files
  alike.
- **A 600-step run** (rank 16, lr 1e-4, `timestep_sampling: reference`, 0.59 MP, 62 pictures of one character with
  captions that describe them) learned the character by about step 400 while the scenes still followed the prompts; a
  prompt without the trigger word kept its subject. At step 600 the pictures show a fine grain.
- **In ComfyUI** (the build below) that LoRA attached to all 524 layers and changed single frames and a 49-frame clip.
  In the clip the scene, the motion and the prompt held; the likeness was clearer in single frames than in the 480 x
  704 clip.
- **Block swap** and `model_source: files` both train, to the same loss as the folder on the GPU.

Checked without a GPU before that: the port gives the same numbers, bit for bit, as the PAN 2 model code in that
ComfyUI build on the same random weights; the prompt tokens equal ComfyUI's for the same text; the released VAE gives
ComfyUI's latents for the same picture and a 49 dB round trip.

</details>

**Getting the model.** Two ways:

- **Hugging Face source** (`model_source: hf`, `model_path: IFM/PAN2`): downloads the diffusers folder, about 81 GB
  (transformer 63, text encoder 15, VAE 2.7), and quantizes the transformer on load in `transformer_quant` (shard by
  shard, so the 58 GB of bf16 weights are never in memory at once).
- **Single files** (`model_source: files`): nobody publishes single files of PAN 2, so there is nothing to download.
  Make them once with [`scripts/pan2/convert_pan2.py`](scripts/pan2/README.md) (on the CPU by default) and set all
  three:

  | File | Size | |
  | --- | --- | --- |
  | `PAN2_int8_convrot.safetensors` | 39.8 GiB | int8 ConvRot, the fp32 norm layers kept |
  | `PAN2_int8_convrot_full.safetensors` | 27.4 GiB | int8 ConvRot, those layers quantized too |
  | `PAN2_nvfp4.safetensors` | 15.5 GiB | NVFP4 (4-bit) |
  | `PAN2_qwen3_5_int8_convrot.safetensors` / `PAN2_qwen3_5_nvfp4.safetensors` | 8.4 / 4.6 GiB | text encoder |
  | `PAN2_vae_fp16.safetensors` | 1.3 GiB | VAE |

  These are the files the ComfyUI build with PAN 2 support loads, so one set serves both. With
  `transformer_quant: auto` a file keeps the format it has.

```yaml
model_path: IFM/PAN2
model_source: files
transformer_file: /models/diffusion_models/PAN2_int8_convrot_full.safetensors
text_encoder_file: /models/text_encoders/PAN2_qwen3_5_int8_convrot.safetensors
vae_file: /models/vae/PAN2_vae_fp16.safetensors
timestep_sampling: reference
```

<details><summary>Memory, measured</summary>

**Memory.** The frozen transformer is 29.4 GB in int8 and 16.6 GB in nvfp4, plus the activations of a step. Measured
with nvfp4 on one RTX 5090 (32 GB), 640 x 928 training pictures, batch 1, rank 16:

| | GPU after loading | Peak while training | Peak with samples | Step |
| --- | --- | --- | --- | --- |
| whole model on the GPU | 17.7 GB | 20.5 GB | 27.0 GB | 0.62 s (compiled) |
| `block_swap: 24` | 9.0 GB | | 13.6 GB | 1.5 s |

So a 24 GB card holds nvfp4 whole for training, and a 16 GB card trains it with `block_swap: 24` (8.6 GB of the
weights then sit pinned in RAM). The samples are the larger load: a 768 x 1152 picture with the 1477-token default
negative. int8 has not been run: expect a 48 GB card, or block swap.

Loading the folder and quantizing it to nvfp4 took about 20 s on that card (from a warm disk cache); the folder's 58
GB are never in memory at once. A token is a 2x2 patch (32 x 32 px), so a 1 MP image is 1024 image tokens.

</details>

<details><summary>How it trains: timesteps, captions, LoRA targets</summary>

**How it trains.**

- **Timesteps.** `timestep_sampling: reference` is IFM's fine-tuning recipe
  ([config/sft_29B_720p.yaml](https://github.com/ifm-ai/PAN2/blob/main/config/sft_29B_720p.yaml)): a uniform draw
  through the fixed shift 9, so half the steps train above sigma 0.9. That recipe is made for 720p video; whether a
  lower shift suits single 1 MP images better is not tested.
- **Loss.** The velocity `noise - x0`, as the reference; the 49 condition and mask channels of the model's input are
  zero for a still (text-to-video).
- **Captions.** PAN 2 reads structured JSON captions only (its "world state" format: `video_style`, `lighting`,
  `subjects_lifecycle`, `events`, ...).
  - Measured on the released weights: a plain sentence gives an unreadable picture, with the default negative, with an
    empty one and without guidance; so does the sentence under `init_frame_visual_description` alone; with a style, a
    subject, one event and the quality block around it the picture is clean.
  - So **a plain caption is wrapped in that structure automatically** (sample and probe prompts too), and a caption
    that already is JSON (it starts with `{`) goes to the model verbatim:

  ```json
  {"video_style":"Photorealistic, sharp detail","lighting":"","perspective_view":"",
   "subjects_lifecycle":[{"subject_id":"<|Subject1|>","display_name":"subject","subject_attribute":""}],
   "init_frame_visual_description":"<your caption>",
   "events":[{"event_index":0,"time_range_sec":"0 to 0","event_description":"<your caption>",
              "camera_motion":[{"time_range_sec":"0 to 0","camera_motion":["static"]}],"contained_actions":[]}],
   "quality":{"video_quality":"High clarity","text_logos_overlays":null,"artifacts":null}}
  ```

  The caption appears twice in it, so a plain caption has room for about 700 of the 1536 tokens. A plain caption gets
  the trigger word in front, as always; a structured one gets it in front of its first subject's `display_name`, so it
  stays valid JSON. Caption dropout trains on the empty prompt, as IFM's `cfg_drop_prob` does (they use 0.05).
- **Captions have to describe their own picture.** The same run on the same pictures with the captions shuffled
  between them lost the prompt within 200 steps: the scenes were gone and the pictures hazy. With matching captions it
  did not happen.
- **LoRA targets.** The six usual groups, each on the video stream and on the text stream of a joint block (`to_q`
  with `add_q_proj`, `ff` with `ff_context`, ...). In the last block the text stream's query, attention output and
  feed-forward layers reach no output, so they are left out. **Token refiner** adds the 4 text-refiner blocks.
- **Keel's face gain and Hull's region gains (changed in 4.25.0).** Before 4.25.0 they did nothing on PAN 2: they
  counted the picture in latent cells while each PAN 2 token holds 2 x 2 of them, so no layer matched. They now work
  on the video stream's layers (a token is a face token when any of its cells is; its region gain is its cells' mean)
  and skip the text stream.
  - A PAN 2 run with `keel_face_gain` or Hull's region gains on trains differently from before.
- **fp32 islands.** The checkpoint keeps the time embedder, every block's norm projection (`norm1.linear`) and text
  modulation table, and the output norm in fp32, and the reference runs them so. They stay fp32 unless a file has them
  quantized (`PAN2_int8_convrot_full`, `PAN2_nvfp4`); quantizing on load covers the block norm projections too (12 GB
  of fp32 otherwise).

</details>

<details><summary>Samples and probes, as pictures and as clips</summary>

**Samples and probes.** Single-frame videos by default, at the released settings: 50 steps at CFG 2.5 on shift 9 with
the model's structured negative prompt (`sample_negative` replaces it). There is no turbo LoRA and no training adapter
for PAN 2. PAN 2 saw images in pretraining but was finished on video alone, so a still shows what the LoRA learned
rather than the model at its best.

**Video samples and probes.** Set `sample_frames` above 1 (*Frames per sample* under the sample settings) and each
sample is a clip, text-to-video at 24 frames per second: 49 frames are 2 seconds, and the count is rounded down to 4k + 1.

The clip is saved as an animated WebP beside its middle frame (`step000200_0.webp` next to `step000200_0.png`); the
Samples tab plays the clip, and everything else (history, the run report, similarity scores) reads the still.

`probe_frames` does the same for likeness probes and prompt checks: each probe is a clip and **its middle frame is
scored**, so the score says how the likeness holds in motion rather than in a still. A plain prompt is wrapped with
the clip's length in its time ranges, and the default negative follows.

Measured on one RTX 5090 with the whole NVFP4 model on the card: a 49-frame 480 x 704 sample at 30 steps takes about
30 s, a 17-frame 512 x 512 probe about 22 s, and the run peaked at 28.6 GB. Keep clips small: a clip costs its frame
count / 4 times a still's tokens, and the VAE decodes all frames at once. In a 200-step check the clips followed the
motion in the prompt and showed the character arriving, as the stills do.

</details>

<details><summary>The LoRA's key format in ComfyUI</summary>

**In ComfyUI.** The LoRA uses the generic key format under the checkpoint's own layer names:

```
diffusion_model.transformer_blocks.<n>.attn.<to_q|to_k|to_v|to_out.0|add_q_proj|add_k_proj|add_v_proj|to_add_out>.lora_down.weight
diffusion_model.transformer_blocks.<n>.<ff|ff_context>.net.<0.proj|2>.lora_up.weight
diffusion_model.transformer_blocks.<n>.(...).alpha
```

</details>

## Wan 2.2 TI2V-5B: text-to-video LoRAs (since 4.25.0)

RulZ AI Trainer trains text-to-video LoRAs for [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
(Apache-2.0, not gated), Wan-AI's 5B, 30-block video model. Pick the **Wan 2.2 TI2V-5B** preset (`wan22_5b`).
Experimental.

**Not yet tested on the real model or in ComfyUI.** Everything so far was checked on the CPU with tiny synthetic
configs. Once you have a Wan 2.2 TI2V-5B config ready, queue the check run cases:

```bash
python -m rulztrainer.checkrun queue --config my_wan22.yaml --only wan22_5b_stills,wan22_5b_clips
```

- **Using the LoRA in ComfyUI.** LoRAs are saved in ComfyUI's format and load on ComfyUI's Wan 2.2 5B model with the
  standard **Load LoRA** node. Not yet tested in ComfyUI.
- **Not supported in this version.** Image-to-video training on the 5B model is not supported (for 14B T2V and I2V,
  see [Wan 2.2 A14B](#wan-22-a14b-since-4270)).

<details><summary>Files, sizes and memory (estimates)</summary>

- **Files and sizes.** Two sources work:
  - **Hugging Face / diffusers** (`model_source: hf`):
    [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers).
  - **Single files** (`model_source: files`, default): from
    [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)
    `split_files/`:

    | Component | File | Size |
    | --- | --- | --- |
    | Diffusion model | `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors` | 10.0 GB |
    | Text encoder (UMT5-XXL) | `text_encoders/umt5_xxl_fp16.safetensors` | 11.4 GB |
    | Text encoder (UMT5-XXL, fp8) | `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.7 GB |
    | Text encoder (UMT5-XXL, int8) | `text_encoders/umt5_xxl_int8_convrot.safetensors` | 5.7 GB |
    | VAE (Wan 2.2 VAE) | `vae/wan2.2_vae.safetensors` | 1.4 GB |

    The VAE is the same Wan 2.2 VAE that PAN 2 uses, and the latent cache is shared with PAN 2.
- **Memory (estimates, not yet measured on hardware).** Transformer weights: bf16 ~10 GB, int8 ~5 GB, nvfp4 ~3 GB.
  UMT5-XXL text encoder (runs only during caption caching): fp16 11.4 GB, fp8 6.7 GB, int8 5.7 GB. Wan 2.2 VAE: 1.4
  GB. `transformer_quant: auto` picks bf16 from 20 GB, int8 from 10 GB, else nvfp4 (estimates).

</details>

<details><summary>Frames, clips, text encoder and samples</summary>

- **Frames and fps.** Clips run at 24 frames per second with 4k + 1 frames (rounded down); frame widths and heights
  are multiples of 32.
- **Stills and clips.** Still images train as one-frame videos. Video clips train when **Frames per training clip**
  (`train_frames`) is above 1, or via the **Training data** preset on the **Train** tab (the video preset uses 49
  frames, about 2 seconds).
  - Suggested starting points, not set automatically: training resolution 640 (about 480p's area), samples 832 x 480
    with 49 frames, LoRA rank 32 with alpha 32 and learning rate 1e-4 (ai-toolkit's values for this model). They may
    change once tested on the real model.
- **Text encoder.** UMT5-XXL, encoding up to 512 tokens.
- **Samples.** Previews render with flow-match Euler at shift 5.0 (40 steps, CFG 5.0), rather than the UniPC sampler
  Wan's own pipeline uses: fine for previews. There is no turbo LoRA.

</details>

## Wan 2.2 A14B (since 4.27.0)

RulZ AI Trainer trains text-to-video and image-to-video LoRAs for Wan-AI's Wan 2.2 A14B models (Apache-2.0, not
gated). Pick **Wan 2.2 T2V-A14B** (`wan22_14b`) for text-to-video or **Wan 2.2 I2V-A14B** (`wan22_14b_i2v`) for
image-to-video.

Wan 2.2 A14B consists of two 14B, 40-block "experts" of the same shape: a high-noise expert for the early, noisy steps
and a low-noise expert for the later steps, switched at noise level `0.875` (T2V) or `0.9` (I2V). Experimental.

**Not yet tested on the real models or loaded in ComfyUI.** Everything so far was checked on the CPU with tiny
synthetic configs, and memory numbers are estimates. Once you have a Wan 2.2 A14B config ready, queue the check run
cases:

```bash
python -m rulztrainer.checkrun queue --config my_wan22_14b.yaml --only wan22_14b_stills,wan22_14b_clips,wan22_14b_i2v_clips
```

- **Using the two LoRA files in ComfyUI.** Checkpoints are saved in ComfyUI format as `<name>_high_noise.safetensors`
  and `<name>_low_noise.safetensors` (for example `job_000200_high_noise.safetensors` and
  `job_000200_low_noise.safetensors`); a one-expert run saves only its file.
  - In ComfyUI's Wan 2.2 workflows, load the `_high_noise` LoRA onto the high-noise model and the `_low_noise` LoRA
    onto the low-noise model. Not yet tested in ComfyUI.

<details><summary>Files and sizes</summary>

- **Files and sizes.** Two sources work:
  - **Hugging Face / diffusers** (`model_source: hf`):
    [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) or
    [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) (`transformer/` =
    high-noise expert, `transformer_2/` = low-noise expert). The diffusers experts are fp32 on disk, about 57 GB each
    (a bf16 single file is about 28.6 GB).
  - **Single files** (`model_source: files`, default): give both expert files or neither: the untrained expert still
    renders its half of each sample, so both are needed. From
    [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)
    `split_files/`:

    | Component | File | Size |
    | --- | --- | --- |
    | High-noise expert (`transformer_file`, fp8_scaled, default) | `diffusion_models/wan2.2_{t2v\|i2v}_high_noise_14B_fp8_scaled.safetensors` | 14.3 GB |
    | Low-noise expert (`transformer_file_2`, fp8_scaled, default) | `diffusion_models/wan2.2_{t2v\|i2v}_low_noise_14B_fp8_scaled.safetensors` | 14.3 GB |
    | High-noise expert (`transformer_file`, fp16) | `diffusion_models/wan2.2_{t2v\|i2v}_high_noise_14B_fp16.safetensors` | 28.6 GB |
    | Low-noise expert (`transformer_file_2`, fp16) | `diffusion_models/wan2.2_{t2v\|i2v}_low_noise_14B_fp16.safetensors` | 28.6 GB |
    | VAE (Wan 2.1 VAE, NOT the 5B's) | `vae/wan_2.1_vae.safetensors` | 254 MB |
    | Text encoder (UMT5-XXL, same as 5B) | `text_encoders/umt5_xxl_{fp16\|fp8_e4m3fn_scaled\|int8_convrot}.safetensors` | 11.4 / 6.7 / 5.7 GB |
    | Lightning turbo LoRA pair (samples only, auto) | `lightx2v/Wan2.2-Lightning` (`high_noise_model.safetensors`, `low_noise_model.safetensors`, Apache-2.0) | 1.23 GB each |

</details>

<details><summary>Memory (estimates)</summary>

- **Memory (estimates, not yet measured on hardware).** Only one expert sits on the GPU at a time while the other
  waits in system RAM. Per expert on the GPU: bf16 28.6 GB, int8 14.3 GB, nvfp4 8.0 GB (`transformer_quant: auto`
  picks bf16 from 40 GB, int8 from 20 GB, else nvfp4).
  - A pair at int8 needs about 15 GB of free system RAM besides GPU memory. UMT5-XXL runs only during caption caching
    (fp16 11.4 GB, fp8 6.7 GB, int8 5.7 GB); Wan 2.1 VAE is 254 MB.

</details>

<details><summary>Experts, optimizer and resume</summary>

- **Experts and switching.** **Experts to train** (`wan_experts`) defaults to `both`: the trainer keeps a LoRA for
  each expert and alternates every **Switch experts every** (`expert_switch_every`, default `10`) optimizer steps, so
  each expert gets about half the run's steps.
  - Set `wan_experts` to `high` or `low` to train one expert alone. Noise levels are drawn evenly inside each expert's
    range (ai-toolkit's method), so `timestep_sampling`, `timestep_shift` and the sigma bounds are ignored (the run
    logs it).
- **Optimizer.** `adamw8bit` is recommended (ai-toolkit's documented choice; the wizard and the Optimizer suggest it).
  Keel and Automagic are allowed: each expert's parameter groups are their own, so Automagic 5's vote pools and
  learning rates never mix the two experts, and the idle expert's state stays untouched. Their effect on likeness is
  still unmeasured.
- **Resume.** A saved state stores each expert's content fingerprint: it moves between this PC and vast.ai, but
  another expert file is refused, even with `resume_force`.

</details>

<details><summary>Frames, image-to-video, starting points and samples</summary>

- **Frames, I2V and starting points.** Clips run at 16 fps with 4k + 1 frames, and sizes are multiples of 16. For
  **Wan 2.2 I2V-A14B**, each clip's first frame is its start picture and still pictures train with themselves as the
  start picture (as ai-toolkit).
  - **Sample start pictures** (`sample_start_images`) sets a start picture per sample prompt by index; leaving it
    empty uses the first frames of the first 3 training clips or pictures.
  - Suggested starting points (ai-toolkit's example, not set automatically): rank 32, alpha 32, learning rate `1e-4`,
    512 px, samples 832 x 480 with 33 frames.
- **Samples.** With **Turbo LoRA** on `auto`, samples use the `lightx2v/Wan2.2-Lightning` LoRA pair (Apache-2.0, 1.23
  GB each; `turbo_lora` high, `turbo_lora_2` low): 4 steps, CFG 1, shift 5, used for samples only and not merged into
  the trained LoRAs. With Turbo LoRA off: 40 steps; T2V uses shift 12 and CFG 4 (high) / 3 (low); I2V uses shift 5 and
  CFG 3.5 / 3.5.

</details>

<details><summary>Not available for Wan 2.2 A14B</summary>

- **Not available for Wan 2.2 A14B.** Refused by `capabilities.py` / `runplan.py`:
  - block swap, compile, kept blocks, model split, data parallel
  - races, async probes
  - fine-tune
  - region weights / watch / steer / sweeps, held-out photos
  - identity loss and alignment, attention localization
  - training maps, Keel face gain, `keel5_fb` / `keel3_fb` / Hull
  - LoRA Isolation, block audit, activation offload, self-training, region and identity features
  - reward steps, and text-embedder training

  Skipped without an error, since both are on by default: the weight average (EMA) and remote render.

  Also not available for A14B LoRAs yet: Test LoRAs, Intruder reduction, Seed soup, Post-hoc EMA and Probe noise check.

</details>

## LTX-2.3: text-to-video LoRAs with sound (since 4.26.0)

RulZ AI Trainer trains text-to-video LoRAs with sound for
[Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), Lightricks' 22B, 48-block dual-stream audio-video
model. Pick the **LTX-2.3** preset (`ltx2`). Experimental.

**Not yet tested on the real model or in ComfyUI.** Everything so far was checked on the CPU with tiny synthetic
configs. Once you have an LTX-2.3 config ready, queue the check run cases:

```bash
python -m rulztrainer.checkrun queue --config my_ltx2.yaml --only ltx23_stills,ltx23_clips_audio
```

- **Using the LoRA in ComfyUI.** LoRAs are saved in Lightricks' format (`diffusion_model.<name>.lora_A/B`) and load in
  ComfyUI's LTX-2 workflows. Not yet tested in ComfyUI.
- **Licence.** LTX-2.3 is under the **LTX-2 Community License Agreement**: free under $10M yearly revenue (companies
  with $10M or more need a paid licence). LoRAs are derivatives and must be shared under the same licence with a full
  copy and its use restrictions; every saved LoRA carries the licence text in its metadata.
- **Not supported in this version.** Image-to-video, IC-LoRAs, the nvfp4 file and LTX-2.0 are not supported.

<details><summary>Files, sizes and memory (estimates)</summary>

- **Files and sizes.** Single files only (`model_source: files`, default; there is no diffusers folder of 2.3):

  | Component | Repo / file | Size |
  | --- | --- | --- |
  | All-in-one model (bf16, default) | `Lightricks/LTX-2.3` `ltx-2.3-22b-dev.safetensors` (transformer, video VAE, audio VAE, vocoder) | 46.1 GB |
  | All-in-one model (fp8) | `Lightricks/LTX-2.3-fp8` `ltx-2.3-22b-dev-fp8.safetensors` | 29.1 GB |
  | Text encoder (Gemma 3 12B, fp8_scaled, default) | `Comfy-Org/ltx-2` `split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors` | 13.2 GB |
  | Text encoder (Gemma 3 12B, bf16) | `Comfy-Org/ltx-2` `split_files/text_encoders/gemma_3_12B_it.safetensors` | 24.4 GB |
  | Text encoder (Gemma 3 12B, fp4_mixed) | `Comfy-Org/ltx-2` `split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors` | 9.4 GB |
  | Distilled turbo LoRA (samples only, auto) | `Lightricks/LTX-2.3` `ltx-2.3-22b-distilled-lora-384.safetensors` | 7.6 GB |

  The all-in-one file holds the transformer, video VAE, audio VAE and vocoder, so `vae_file` can stay empty. The
  tokenizer comes from the Gemma 3 12B file; the text encoder runs only while captions are cached, and
  `max_token_length` is fixed at 1024. The nvfp4 file (`Lightricks/LTX-2.3-nvfp4`) is refused (unsupported format).

  `model_path` and `sample_model_path` take a local file or folder, `Lightricks/LTX-2.3` or `Lightricks/LTX-2.3-fp8`.
  Anything else is an error that names the setting. With the default source (`model_source: files`) your own file goes
  in `transformer_file` instead: `model_path` is then one of the two repos, and a local path there is an error.
- **Memory (estimates, apart from one figure).** Measured on an L40S (48 GB), int8, 512 px, batch 1, LoRA rank 8: 19.9 GB
  on the card after loading. Transformer weights: bf16 38.0 GB, fp8 file 21.0 GB; quantized
  on load (`transformer_quant` int8 / nvfp4 as for other families): int8 about 19 GB, nvfp4 about 11 GB.
  - Gemma 3 12B text encoder (runs only during caption caching): fp8_scaled 13.2 GB (default), bf16 24.4 GB, fp4_mixed
    9.4 GB. `transformer_quant: auto` picks bf16 from 64 GB, int8 from 32 GB, else nvfp4 (estimates).

</details>

<details><summary>Frames, sound and samples</summary>

- **Frames and fps.** Clips run at 24 frames per second with 8k + 1 frames (rounded down; 49 is 2 seconds); frame
  widths and heights are multiples of 32. Suggested starting points, not set automatically: training resolution 512
  px, samples 768 x 512 with 49 frames, LoRA rank 32 with alpha 32 and learning rate 1e-4 (Lightricks' `ltx-trainer`
  t2v LoRA defaults). They may change once tested on the real model.
- **Sound.** Clips with a sound track train voice and sound together with the video: the LoRA learns both streams
  (`loss = video + audio_loss_weight x audio`, default `1.0`, set in the Dataset / video section as **Audio loss
  weight**).
  - Clips without a sound track, clips in *Spread over the whole video* mode, and still images train video only; the
    audio layers are left untouched on those batches. The dataset log reports `Clips with sound: N of M`.
- **Samples.** With **Turbo LoRA** on `auto`, samples use Lightricks' distilled LoRA
  (`ltx-2.3-22b-distilled-lora-384.safetensors`, 7.6 GB, downloaded once): 8 steps, CFG 1, used for samples only and
  not merged into the trained LoRA. With Turbo LoRA off: 30 steps, CFG 3 (audio CFG 7). Clip samples are saved as
  `<name>.mp4` with sound beside the animated `.webp`, and the **Samples** tab plays the MP4 with sound where present.

</details>

<details><summary>Not available for LTX-2.3</summary>

- **Not available for LTX-2.3.** Because LTX-2.3's video VAE uses 32 px latent cells and sets no attention token
  layout, these features are refused: region weights / watch / steer / sweeps, held-out images, identity loss and
  alignment, attention localization, training maps, Keel face gain and `keel5_fb` / `keel3_fb` / Hull, reward steps,
  and text-embedder training. `max_token_length` is fixed at 1024.

</details>

### LTX-2.5 (since 4.26.0)

Pick the **LTX-2.5** preset (`ltx25`,
[Lightricks/LTX-2.5-Diffusers](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)) to train text-to-video LoRAs with
sound on LTX-2.5 (22B, 48 dual-stream blocks). Experimental. **Never run on the real model; the real 2.5 tensor names
have not been seen.** Queue the check run cases once a config is ready:

```bash
python -m rulztrainer.checkrun queue --config my_ltx25.yaml --only ltx25_stills,ltx25_clips_audio
```

- **Source and gated access.** Hugging Face diffusers repo only (`model_source: hf`; the default `files` is refused,
  and selecting LTX-2.5 in the WebUI switches to Hugging Face and hides the single-file fields). The repo is gated:
  accept the licence on Hugging Face and run `hf auth login` before the first download. Gemma 4 needs `transformers`
  5.14.1 or later.
- **Licence.** **LTX-2.x Community License Agreement** (<https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x>),
  a different licence from 2.3's. Free under $10M yearly revenue. When you give a 2.5 LoRA to anyone, you must tell
  them in writing that it is under this agreement.
  - A company with $10M or more yearly revenue needs a paid licence from Lightricks before using it, and you may not
    give it to such a company unless it has one. Saved 2.5 LoRAs carry `license`, `license_link` and `license_notice`
    in their metadata.
- **Not supported.** The split ComfyUI files in `Lightricks/LTX-2.5`, single files, and image-to-video are not
  supported yet.

<details><summary>What is downloaded, and memory (estimates)</summary>

- **What is downloaded.** Only `transformer_full` (the trainable full model, about 38 GB bf16), `connectors`, `vae`,
  `audio_vae`, `vocoder`, `text_encoder` (Gemma 4, about 24 GB, used only while captions are cached;
  `max_token_length` is fixed at 1024), `tokenizer` and `scheduler`. Never the distilled `transformer/`, the diffusion
  decoder or the upsamplers.
- **Memory (estimates, not yet measured on hardware).** Transformer weights: bf16 ~38 GB, int8 ~19 GB, nvfp4 ~11 GB.
  `transformer_quant: auto` picks bf16 from 64 GB, int8 from 32 GB, else nvfp4.

</details>

<details><summary>Training, captions and samples</summary>

- **Training and captions.** Same as LTX-2.3: video and sound, **Audio loss weight**, the same 17 target groups, 24
  fps clips with 8k + 1 frames, rank 32 and lr 1e-4 suggested, and the same features turned off. LTX-2.5 was trained
  on long single-paragraph audio-visual captions and does worse on short ones: write full single-paragraph captions
  for both training datasets and sample prompts.
- **Samples.** With **Turbo LoRA** on `auto`, samples use Lightricks' 2.5 distilled LoRA
  (`ltx-2.5-22b-distilled-lora-450-bf16.safetensors`, 9.7 GB, from the same repo): 8 steps, CFG 1, samples only. Off:
  30 steps, CFG 3 (audio 7). Clip samples save `<name>.mp4` with sound beside the animated `.webp` and play in the
  **Samples** tab as for 2.3.

</details>

## Video clip training (PAN 2, MiniMax H3)

The video models train on **video clips** as well as on pictures: [PAN 2](#pan-2), the original
[MiniMax H3](#minimax-h3) (the 33B video + audio model, FL2VA),
[Wan 2.2 TI2V-5B](#wan-22-ti2v-5b-text-to-video-loras-since-4250), [Wan 2.2 A14B](#wan-22-a14b-since-4270) (T2V-A14B
and I2V-A14B), [LTX-2.3](#ltx-23-text-to-video-loras-with-sound-since-4260) and [LTX-2.5](#ltx-25-since-4260).

Not MiniMax-H3-Image and not P-H3-Image: those are image models and refuse clips. Experimental.

**How to use it.** Put video files (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v`) in the dataset folder with a
caption file of the same name beside each one (`walk.mp4` + `walk.txt`), as for a picture, and set *Frames per
training clip* (`train_frames`, on the Training tab next to the flip switch, shown for the video models) above 1.

Pictures in the same folder still train as stills, so one dataset can mix both. With `train_frames: 1` (the default)
video files are left out, and the log says how many. The Dataset tab's upload and folder copy take video files too.

**Voices on MiniMax H3 (experimental, not tested on the real weights).** Clips in real time train with their own
sound. Plain sound recordings (`.wav`, `.mp3`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`) train a voice with no video:
one spoken line per file, with a `.txt` of the same name holding the exact words, up to 15.083 s.

The Dataset tab takes and counts them. Train only your own voice or a voice you have permission to use. The MiniMax H3
help topic (Voices and sound) has the rules.

| Setting | What it does |
|---|---|
| `train_frames` | Frames per clip; 1 = pictures only |
| `train_video_mode` | `fps` (default): the start of the video in real time. `spread`: the whole video squeezed onto the clip's frames |
| `video_resolution` | A clip's size as a square-equivalent side in px (default 512; 0 = the run's first training resolution) |
| `audio_loss_weight` | LTX-2.3, LTX-2.5 and MiniMax H3 only: weight of the audio loss (default 1.0; 0 trains video only) |
| `audio_preservation_weight`, `audio_preservation_every` | MiniMax H3 only, experimental (4.158.0). Default 0 (off) and every step |

<details><summary>These settings in detail</summary>

- **`train_frames`** counts frames at the model's own rate, on the model's own grid:

  | Model | Frames per second | Frame count |
  |---|---|---|
  | PAN 2, Wan 2.2 TI2V-5B | 24 | rounds down to 4k + 1 (49 is 2 s) |
  | Wan 2.2 A14B | 16 | rounds down to 4k + 1 (33 is about 2 s) |
  | LTX-2.3, LTX-2.5 | 24 | rounds down to 8k + 1 (49 is 2 s) |
  | MiniMax H3 | 24 | rounds up to 17n + 5 (22, 39, 56, ...: the H3 VAE encodes 17 frames into 5 latent frames) |

- **`train_video_mode: fps`** keeps the motion at its own speed. The rest of a longer video is left out, and a video
  too short for that is spread instead.
- **`train_video_mode: spread`** takes evenly spaced frames, which speeds motion up. On LTX-2.3 and LTX-2.5, `spread`
  clips train video only, without sound.
- These are ai-toolkit's two modes (`auto_frame_count` + `trim_auto_frame_count_tail`, which it recommends for MiniMax
  H3, and `shrink_video_to_frames`). Trim your videos to the part you want.
- **`video_resolution`** keeps the video's aspect ratio. A clip costs about one picture per latent frame: PAN 2 and
  Wan 2.2 make one per 4 frames, LTX-2.3 and LTX-2.5 one per 8 frames, H3 5 per 17. So a 39-frame H3 clip at 512 holds
  12 latent frames.
- **`audio_loss_weight`** acts on clips with sound (`loss = video + audio_loss_weight x audio`). On MiniMax H3 it also
  weights sound recordings (0 leaves them out); H3 sound is experimental and not tested on the real weights.
- **`audio_preservation_weight`** and **`audio_preservation_every`**: after each batch without sound, hold the LoRA's
  sound to the model's own; see [Audio preservation](#audio-preservation-audio_preservation_weight-experimental).

</details>

#### Audio preservation (`audio_preservation_weight`, experimental)

For MiniMax H3: a second pass on batches without sound that keeps the model's own sound while a LoRA trains on
pictures or silent clips. Set `audio_preservation_weight` to 0.1 as a start. Not run on the real weights.

<details><summary>How it works, and what it costs</summary>

MiniMax H3 has no audio-only layers: every layer a LoRA changes also carries the audio stream, so a LoRA trained on
pictures or silent clips can wear down the sound the model makes with its videos.

With `audio_preservation_weight` above 0 (0.1 is a start), each batch without sound (pictures, silent clips, and clips
whose sound is left out at `audio_loss_weight: 0`; never sound recordings) gets a second pass after its backward, on
the steps `audio_preservation_every` picks (default 1, every step): the model is given made-up sound (Gaussian
latents) at a random noise level on a 56-frame zeros clip of 128 px, with the batch's captions, and its audio
prediction is held to the one it makes there with the LoRA at 0 (mean squared error, times the weight, scaled like the
batch's own loss).

The video side is never in the loss. The levels follow the two schedulers (a uniform base time on shift 12 for the
video and 3 for the audio), and the draws come from a generator of their own seeded by the run's seed, the step and
the batch's items, so the run's other random draws are the same with or without it.

The step line reports it as `audio keep`: 0 while the LoRA is fresh, and small after. It costs one forward with the
LoRA off and one forward and backward with it on, on about 190 audio rows and 270 video tokens per item beside the
captions. Not with a full fine-tune or a parallel race; other families ignore it.

Ported from AkaneTendo25's musubi-tuner (`--h3_audio_preservation_loss_weight`, which draws it with a probability
instead of every N steps and leaves the video side out). Not run on the real weights: listen to clip samples with and
without it.

</details>

**Training data presets.** For a video model the Train tab has a *Training data* menu beside the model:

| Preset | Clip frames | LoRA layers | Photos train |
|---|---|---|---|
| Video only | about 2 s (H3 39; PAN 2 / Wan 2.2 TI2V-5B / LTX-2.3 / LTX-2.5 49; Wan 2.2 A14B 33; a count above 1 already set stays) | the model's default layers, every block | (no photos) |
| Photos only | 1 (video files left out) | feed-forward only (`ffn_up_gate`, `ffn_down`), `lora_blocks: all` | the same |
| Photos + video (mixed) | as Video only | as Video only, plus the feed-forward layers where the default leaves them out (LTX) | feed-forward only (`still_lora_targets`) |

The menu only fills in the settings below it; change any of them afterwards and the run takes yours. Loading a config
shows the preset it matches, or none.

#### Mixed datasets (photos and clips)

| Setting | What it does |
|---|---|
| `still_lora_targets` | The LoRA layer groups a batch of photos trains (e.g. `[ffn_up_gate, ffn_down]`). `[]` (default) = what clips train. Each must be one of `lora_targets` |
| `still_lora_blocks` | The blocks a batch of photos trains (e.g. `20-49`, Fizgig's split for H3). `""` (default) = `lora_blocks` |

With no clips in the dataset the two settings become the LoRA's layout. They are refused in a configuration race and
in a full fine-tune.

<details><summary>How a mixed batch trains</summary>

adamanthy's mixed recipe for MiniMax H3: photos train the feed-forward layers, clips train attention and feed-forward
("very experimental", in his words, but "working wonders"; his fork also keeps photos off the blocks that carry
motion, which `still_lora_blocks` does).

A batch is all photos or all clips (buckets hold one frame count). On a batch of photos the rest of the LoRA still
acts in the forward, so the photo is rendered by the whole LoRA, and the gradient still flows through it to the layers
before; only those weights learn nothing from the batch.

Their gradient is left empty (not zero), so an optimizer step of photos alone does not move them through momentum or
weight decay, and a clip earlier in the same step keeps its gradient (gradient accumulation). Masked blocks at the
start of the model also let the backward of a photo batch stop early.

With no clips in the dataset the two settings simply become the LoRA's layout (`lora_targets` / `lora_blocks`), so no
layer is made that never trains. Not in a configuration race or a full fine-tune (refused at the start). With
`compile_model` on, the first photo batch compiles one more graph per block shape.

</details>

<details><summary>What happens to a clip</summary>

What happens to a clip:

- **Reading.** PyAV (`av`, which brings its own FFmpeg; installed with the requirements) reads the frames in one pass,
  turns phone videos upright, and the frames are resized and centre-cropped to the clip's bucket. Clips batch only
  with clips of the same size and length.
- **Latents.** The family's own video VAE encodes the whole clip once and the latents are cached like a picture's
  (named after the file, the frame count, the mode and the frame rate, so a change of any of them encodes again);
  `flip_augment` mirrors every frame.
  - PAN 2: the Wan 2.2 VAE, `[48, (F - 1) / 4 + 1, H/16, W/16]`. MiniMax H3: its own VAE's chunked encode (17 frames
    per chunk, the last 3 latents dropped, ImageNet-normalized as for a picture), `[24, 5n + 2, H/16, W/16]`.
- **Captions.** MiniMax H3 reads the caption as it is. PAN 2 wraps a plain caption in its structured format with the
  clip's length in the time ranges (a JSON caption stays as it is); write JSON captions to describe the motion in
  events of their own.
- **The model.** PAN 2 trains the clip text-to-video, all latent frames noised, the way IFM's trainer runs t2v.
  - MiniMax H3 trains it on the t2va layout diffusers' pipeline builds for a clip (`build_packed_sequence`): the
    latent frames frame-major at their own rotary times (5/3 per frame in the VAE's 1-4-4-4-4 grouping), and audio
    rows for the clip's length (40 per second per stereo channel: 65 per channel for 39 frames).
  - For a clip without a trained sound track they are the silence latent of a 15 s zero waveform noised to the audio
    sigma, as for a picture, never in the loss; a real-time clip with sound trains its own sound there.
  - The port's clip forward is checked against diffusers' `MiniMaxH3Transformer3DModel` on that layout
    (tests/test_video_clips.py).
- **The loss** is the plain flow loss over every latent cell of every frame. Face crops, region weights, the identity
  loss, the alignment losses, training maps and region sweeps read pictures: they act on the stills of a mixed set and
  leave the clips alone. LoRA Isolation refuses clips. Time per step and memory grow with the latent frames; the
  checkpointing calibration measures the largest clip.

</details>

**Samples and probes as clips** work on every video model: *Frames per sample* (`sample_frames`) and *Frames per
probe* (`probe_frames`), as described under [PAN 2](#pan-2).

On MiniMax H3 a clip sample is text-to-video on the same layout (its audio rows denoised alongside) and decoded by the
VAE's own chunked decoder, with its sound in an MP4 beside the animated WebP; the turbo LoRA was distilled on video,
so 8-step clip samples are what it was made for.

The released H3 makes 5-15 s clips (121-360 frames); shorter ones are what samples can afford.

<details><summary>Long H3 clips (since 4.47.0)</summary>

**Long H3 clips** (since 4.47.0). Past about 99,900 packed rows in one forward (batch x sequence: a clip of about 14 s
at 768 x 1344, longer at smaller sizes) the value rows of H3's fused attention projection span more than 2^31
elements, and PyTorch's memory-efficient attention addresses them in 32-bit, so it read the wrong memory and the clip
trained and sampled on noise (found by kohya-ss/musubi-tuner#1089 and AkaneTendo25's musubi-tuner fork).

Such a forward now copies the value rows first; shorter ones are unchanged. Not run here on a clip that long.

</details>

**Pictures that steer MiniMax H3 sample clips.** Both options are off by default, act on samples only, and have not
yet run inside a training run:

- *Sample start pictures* and *Sample end pictures*: a clip begins (and ends) on your picture. FL2VA base.
- *Sample reference pictures*: one or two pictures per prompt, named in it. Ref2VA base.

<details><summary>Clip samples on a first and last frame (FL2VA)</summary>

**MiniMax H3 clip samples on a first and last frame** (FL2VA, `sample_start_images` / `sample_end_images`; off by
default). Give *Sample start pictures* (one path per line, by sample prompt, repeated when there are fewer) and each
sample clip starts on that picture; *Sample end pictures* (optional, the same way) makes it end on one too.

They need `sample_frames` above 1 and the FL2VA base (on stills or the Ref2VA base they are ignored, with a warning in
the log, and the clips render text-only as before), and an end picture needs a start picture.

The pictures (or a video's first frame) are centre-cropped to the sample's size, encoded by the H3 VAE and ride as
condition rows, the way the FL2VA checkpoint was built for (diffusers' fl2va layout, ComfyUI's keyframes): their own
rows right after the text on the clip's grid, at the clip's first and last frame on its rotary clock, a trace of noise
blended in at 0.999 (seeded by the sample seed, as ComfyUI does), held at time 0.999 for every step with the video
tag, and never denoised.

The clip's own noise is the text-only sample's (the same seed gives the same starting noise).

Samples only: likeness probes, prompt checks and training never see the pictures (Fizgig does not train with keyframes
either: its training loss packs none, only its previews do), and such samples render on this machine, never on a
remote render helper.

Not the same as ComfyUI's *MiniMax H3 Image to Video* node: that node also shows the pictures to the text encoder
("<Picture 1>: " vision blocks of Qwen3-VL), which RulZ AI Trainer does not load; the text-only equivalent in ComfyUI
is a plain text encode with *Add Guide for MiniMax H3* at frame 0 and -1 (Fizgig's previews do the same).

Checked without weights against diffusers' `MiniMaxH3Transformer3DModel` on its fl2va layout and against Fizgig's H3
port (tests/test_h3_keyframes.py, tiny random models in fp32: at most 1.4e-6 on outputs up to 4.6 against diffusers,
1.2e-7 against Fizgig).

On the real weights only through the stand-alone script (2026-12-02, RTX 5090, int8 FL2VA file, 39 frames at 512 x
768, 30 steps): about 25 s and 28.5 GB, the first frame 28.6 dB and the last 35.6 dB from the start and end pictures.

**Not yet run inside a training run** (sample rounds next to the training model) and not compared with ComfyUI's
frames. `scripts/check_h3_keyframes.py` renders one such clip on a GPU and compares it with ComfyUI's frames; pass
`--tokenizer-path` only with MiniMaxAI/MiniMax-H3's `tokenizer/` folder (left empty it is downloaded).

</details>

<details><summary>Clip samples on reference pictures (Ref2VA)</summary>

**MiniMax H3 clip samples on reference pictures** (Ref2VA, `sample_reference_images`; off by default). Give *Sample
reference pictures* one line per sample prompt (by index, never repeated: an empty or missing line leaves that prompt
text-only), each with one or two picture paths separated by `;`, and name them in the prompt as `<Picture 1>` /
`<Picture 2>`.

They need `sample_frames` above 1 (ComfyUI's *MiniMax H3 Reference to Video* node makes clips only) and the Ref2VA
base, judged on the model the samples render as for the first / last frames (on stills, the FL2VA base or another
model they are ignored with a warning in the log, and the samples render as before); more than two pictures in one
entry is refused.

Each picture is scaled, keeping its aspect and never up, to the sample's pixel area with its sides rounded to
multiples of 32 (the node's default `match`; diffusers' pipeline uses a 2048 px short edge instead) and conditions the
clip twice, as the node and diffusers' ref2va blocks do: the text encoder reads the prompt as `<Picture 1>: ` + the
picture's vision block (Qwen3-VL's vision tower, 27 blocks, with its DeepStack features and 3D rotary positions), then
the prompt, and the vision rows carry the video tag in the transformer.

And the picture's VAE latent rides as condition rows after the text on its own grid, one rotary step per picture ahead
of the clip, at time 0.999 with the video tag (a trace of noise blended in, seeded by the sample seed).

Qwen's vision tokens typed into the prompt (`<|image_pad|>` and the like) are taken out of it, with a warning.

With a CFG above 1 the unconditional pass is the negative prompt alone, without the pictures (ComfyUI puts them on the
positive conditioning only; diffusers runs this checkpoint without one, it is guidance-distilled): use CFG 1.

The vision tower is in the text encoder file already used: Comfy-Org's three `qwen3vl_32b_minimax_h3_*` files each
hold it in bf16 (1.19 GB, no extra download); with the `MiniMaxAI/MiniMax-H3` repository it is in
`text_encoder/model-00014-of-00014.safetensors`, which the trainer then downloads (3.3 GB, once).

It is loaded only when reference pictures are set, at the start while the text encoder is loaded for caching, runs in
fp32 (0.6B parameters, about 2.4 GB plus the picture's activations; on the text encoder's GPU or another of the run's
GPUs with about 4 GB free, else on the CPU, always on the CPU with `text_encoder_device: cpu`), and is freed before
the language model reads the prompts.

A text encoder file whose vision tensors are quantized, or that has none, is refused at the start.

The pictures are read once at the start: the prompts' features, row tags and the pictures' pixels (what the VAE
encodes at render time) are cached in the text cache, named after the prompt, each picture file (path, size, time) and
the sample size.

They are read as training pictures are: upright, transparency on white, other colour profiles converted to sRGB and
16-bit grey scaled to 8 bits. Before, a cut-out PNG was read on the colour its transparent pixels hold (often black),
a 16-bit grey picture as white, and a Display P3 photo in slightly wrong colours. Such a picture is encoded again once;
the cache of every other picture is kept.

A picture changed during the run is said once in the log and the samples keep the one read at the start; the next
start encodes the new one. The transformer's sequence grows by about (w/32)(h/32) rows per picture in the text and as
many again as reference rows (about 1,000 each for a 1 MP sample), on every step.

Samples only: likeness probes, prompt checks and training never see the pictures, and these samples render on this
machine, never on a remote render helper.

Checked without weights (tests/test_h3_reference.py, tiny random models in fp32): the transformer against diffusers'
ref2va layout with two pictures of other aspects (at most 1.7e-6 on outputs up to 4.7), the prompt encoding against
diffusers' `get_qwen3vl_prompt_embeds` (identical numbers), the picture patches against transformers' image processor;
the real vision tower was loaded from the nvfp4 file and run on the CPU.

On the real weights only through the stand-alone script (2026-12-02, RTX 5090, int8 Ref2VA file, one reference, 39
frames at 512 x 768, 30 steps): the tower loaded from the int8 text-encoder file, about 25 s and 28.5 GB, the subject
kept the reference's look.

**Not yet run inside a training run** and not compared with ComfyUI's frames. `scripts/check_h3_reference.py` renders
one such clip on a GPU and compares it with ComfyUI's frames.

</details>

<details><summary>Run on the real models (RTX 5090, November 2026)</summary>

**Run on the real models** (one RTX 5090, 32 GB, November 2026). The test set was 16 short clips made from 16 pictures
of one fictional character (slow camera push-ins, pull-backs and tilts, 3 s at 24 fps, the picture's caption plus a
sentence for the camera move) and 16 other pictures of her as stills: a check that the path works, not a measure of
what real footage teaches.

- **MiniMax H3** (Comfy-Org's int8 FL2VA file, AdaLN pruned on load, the circlestone-labs image adapter (the default
  before 3.15.0), rank 16, lr 1e-4, `adamw8bit`, `timestep_sampling: reference`; clips of 39 frames = 12 latent frames
  at 416 x 640, stills at 640 x 928).
  - Clip latents for 32 items cached in 41 s. The checkpointing calibration measured the 39-frame clip (12,583 tokens
    with the caption): 7 of 50 blocks kept, 27.6 of 31 GB at the peak; 1.4-1.6 s per step averaged over clips and
    stills, 7.7 GB of RAM.
  - **The step-0 clip samples** (39 frames, 8-step turbo LoRA, 8-15 s each) were clean text-to-video with the prompt's
    motion: a woman turning to the camera and smiling under a push-in, a dog running at the camera; that is the port's
    first multi-frame output on the real weights.
  - By step 200 the woman in the trigger prompt's clip had the character's face and hair, and the motion held through
    step 400; the prompt without the trigger stayed a dog.
  - **Clip probes** (22 frames, 512 x 512, 2 seeds, about 8 s a probe; the middle frame scored): face 16.8 % at step
    0, 25.7 % at 50, 40.4 % at 100, framing kept by the prompt check.
- **PAN 2** (the diffusers folder, NVFP4 on load, the same recipe; clips of 33 frames = 9 latent frames at 416 x 640):
  clip latents cached in 10.5 s; 20 of 44 blocks kept at 9,683 tokens, 28.1 of 31 GB; about 1.8 s per step with
  torch.compile, 4.4 GB of RAM.
  - Step-0 clip samples (33 frames, 30 steps at CFG 2.5) took 27 s each, 17-frame probes about 5 s.
  - The base model's step-0 clip of the character prompt had a text-like smear across the face at this size (before
    any training; earlier 480 x 704 clips had none); at step 300 the clip was clean, showed the character, and kept
    the prompt's turn and smile, and the dog prompt stayed a dog.
  - Clip probes: face 1.4 % at step 0, 7.6 % at 150, 16.0 % at 300.

</details>

Not run: clip training with block swap or two GPUs, `train_video_mode: spread`, real footage, longer clips than 39
frames, and how a clip-trained LoRA behaves in ComfyUI.

## SDXL

RulZ AI Trainer trains **LoRAs for SDXL** (Stability AI's 2.6B UNet with two CLIP text encoders), and for the SDXL
fine-tunes most checkpoints are made from (Illustrious, Pony, NoobAI and so on). Pick the **SDXL-Base-1.0** preset
(`stabilityai/stable-diffusion-xl-base-1.0`, about 7 GB to download), or point `transformer_file` at one all-in-one
`.safetensors` checkpoint. Added in 3.23.0. Experimental.

**Status: not yet run on the real model.** Nothing has been trained on real SDXL weights yet: no step, sample or saved
LoRA has been checked in ComfyUI. What was checked is the code, with unit tests and small random UNets that match the
published layout. The first real run should compare its step-0 sample with the diffusers pipeline's picture of the
same prompt and seed.

**What it trains.** A LoRA on the UNet only, as OneTrainer, ai-toolkit and Fizgig train SDXL; the text encoders
(CLIP-L and OpenCLIP bigG) and the VAE stay frozen.

**The LoRA file.** Saved in kohya's format: `lora_unet_<UNet module path with underscores>.lora_down.weight`,
`.lora_up.weight` and `.alpha`, the layout ComfyUI's *Load LoRA* node, AUTOMATIC1111 and kohya's own scripts read. Add
the standard node (model and CLIP) after *Load Checkpoint* with the SDXL checkpoint; only the UNet is changed.

<details><summary>Targets, loss, timesteps, captions, sizes and samples</summary>

- **Targets** (the Target layers boxes): `q`, `k`, `v`, `o` (the self- and cross-attention of every one of the UNet's
  70 transformer blocks), `ffn_up_gate` and `ffn_down` (the feed-forward's in and out), and `proj` (each transformer's
  `proj_in` and `proj_out`). All seven are on by default. The block list takes block numbers 0 to 69.
- **Loss.** The model's own DDPM loss: epsilon prediction by default. `sdxl_prediction` (auto, epsilon or
  v_prediction) and `sdxl_zero_terminal_snr` set the other kind; `auto` reads the model's `scheduler_config.json`, or
  a single file's `v_pred` and `ztsnr` keys or its metadata (modelspec's and kohya's), and falls back to epsilon. A
  model named v-pred that does not say so gets a warning in the log. The saved LoRA of a v-prediction model says so.
- **Timesteps.** `timestep_sampling: reference` draws the model's own uniform DDPM timesteps and is the one to use
  (the wizard recommends it); `logit_normal` is accepted but warns, because it draws noise levels SDXL was not trained
  on. `loss_weighting: min_snr` works; `sigma_sqrt` does not.
- **Captions.** Both text encoders read 77 tokens, so `max_token_length` is held at 77 and longer captions are cut. An
  empty caption (caption dropout) and an empty negative prompt are the encoded empty text.
- **Sizes.** Training resolutions are bucketed in steps of 64 px. The VAE runs in fp32; the UNet trains in bf16.
- **Samples and probes.** They render with Tianwei Yin's DMD2 turbo LoRA (`tianweiy/DMD2`,
  `dmd2_sdxl_4step_lora.safetensors`, downloaded when `turbo_lora` is `auto`), switched on for sampling and off for
  training: 8 steps at CFG 1 with an LCM sampler (each step jumps to the predicted clean image and re-noises it to the
  next level).
  - The LoRA also covers the UNet's convolutions, which are applied by forward hooks while sampling. `turbo_lora: ""`
    turns it off: then samples use a DDIM-equivalent (Euler) sampler, 30 steps at CFG 6. Shift does not apply.

</details>

<details><summary>Where the model comes from</summary>

**Where the model comes from.** *Hugging Face source*: the diffusers folder or repo (`unet/`, `text_encoder/`,
`text_encoder_2/`, `vae/`). *Single files source*: one all-in-one checkpoint in `transformer_file`; the VAE and both
text encoders are read from the same file unless you set `vae_file` / `text_encoder_file`.

With `transformer_file` empty, `sd_xl_base_1.0_0.9vae.safetensors` (SDXL 1.0 base with the 0.9 VAE baked in, not
gated) is downloaded from `stabilityai/stable-diffusion-xl-base-1.0`. Nothing is downloaded from Comfy-Org for SDXL
(the quantization and download-format choices do not apply).

A checkpoint is recognized as SDXL by its header, so a file named `ponyDiffusionV6XL.safetensors` or
`illustrious.safetensors` needs no extra setting.

</details>

<details><summary>What is refused, and which optimizers work</summary>

**What is refused.** Picking SDXL greys these out in the WebUI (Train tab and Wizard) with the reason, and a config
file that sets one stops the run at the start with a message naming the setting (since 3.26.0 both read one table, see
[Settings a model cannot use](#settings-a-model-cannot-use)):

- `block_swap`, `multi_gpu: model_split`
- `activation_offload`, `checkpoint_save_attention`, `checkpoint_keep_blocks` above 0
- `attn_localize`, `id_align`, `body_align`, `training_maps`
- the `keel5_fb`, `keel3_fb` and `hull` optimizers, a Keel face gain above 0
- `transformer_quant` or `sample_model_quant` other than auto, none, int8 or int8_convrot (so `nvfp4`)
- `loss_type` other than mse, `loss_weighting: sigma_sqrt`
- `finetune`, `network_type` other than lora, psoft or hra, `dora`
- `train_text_embedder`, a set `sample_lora` or `training_adapter`, and video clips

Data parallel on two GPUs works. The other optimizers (adamw, adamw8bit, adafactor, automagic3 / automagic5, keel5,
keel3, muon, normuon, came, prodigyplus) work. `compile_model` works too: it compiles the UNet's 70 transformer blocks
one by one (the resnets and samplers stay uncompiled).

</details>

<details><summary>int8 UNet (since 3.26.0)</summary>

**int8 UNet** (since 3.26.0). `transformer_quant: int8` or `int8_convrot` trains the LoRA on a UNet whose transformer
blocks hold int8 weights: the plain linear layers of their attention and feed-forward (640 wide and up; under
`int8_convrot` the 640-wide ones of the outer stages stay plain int8, because the rotation needs widths in steps of
256).

The convolutions, norms, embeddings and each transformer's `proj_in` / `proj_out` stay bf16, so the saving is about 2
GB of the UNet's 5 GB. The sample model follows `sample_model_quant` the same way. The LoRA file is unchanged (same
keys as on the bf16 UNet).

`nvfp4` is refused, and the CLIP text encoders are not quantized (`text_encoder_quant` is greyed out). Unit-tested on
small random UNets only: not run on the real model or a GPU, and the quality cost is not measured.

</details>

## Using the LoRA in ComfyUI

Copy the trained `.safetensors` into `ComfyUI/models/loras/` and add a standard **Load LoRA** node after *Load
Diffusion Model*.

Current ComfyUI builds run MOSS-Image, Krea 2, Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B, Z-Image, Ideogram 4,
MiniMax H3, P-H3-Image and MiniMax-H3-Image natively, so no plugin is needed (SDXL LoRAs load in the same node: see
[SDXL](#sdxl)). For the other models see their own sections. Three exceptions:

- **FIBO 2.0**: ComfyUI runs the model, but its LoRA loader does not map the diffusers layout RulZ AI Trainer saves
  FIBO LoRAs in; use them in diffusers (see [FIBO 2.0](#fibo-20-bria-training-on-dev-using-the-lora-on-edit-turbo)).
- **PAN 2**: stock ComfyUI does not know the model; use a build with PAN 2 support (see [PAN 2](#pan-2)).
- **Ostris MGIT**: needs Ostris' custom nodes (see [Ostris MGIT](#ostris-mgit-experimental-preview)).

**Copy to ComfyUI** (a run's files in the new UI; Monitor > Log & files, or Previous Runs > Saved files, in the
classic one) copies the picked LoRA into your ComfyUI `models/loras` folder, in a subfolder per model family unless
you switch that off in the gear button's dialog.

The gear button sets that folder (in the new UI also Settings > ComfyUI), and **Detect** finds it through the RulZ
ComfyUI Launcher (a ComfyUI in WSL is reached as `\\wsl.localhost\<distro>\...`). A file with the same name and
content is reported as already there; a different one asks whether to replace it or keep both.

The copy is written under a temporary name (`.part`) and renamed when complete. Since 4.14.0.

**The info card.** Beside the copy the trainer also writes two files, so the folder itself says how to use the LoRA:

- `<name>.rulz.json`: the trigger word, the strength, steps and CFG, a turbo or sample LoRA, and the companion LoRAs
  you tested with.
- `<name>.preview.png`: one picture of what the LoRA was trained to make. **It is a picture of your subject**: if the
  ComfyUI folder is shared or synced, the picture goes with it.

To switch it off, untick **Write an info card beside each copy** in the ComfyUI folder settings (on by default).

<details><summary>Where the card's numbers come from, and what it never does</summary>

- `<name>` is the name the copy got (with **Keep both** its number too). A pair of expert files gets one card.
- **Strength** is the one you picked in Test LoRAs: open **Pick** on a column, then press **Download** or **Copy to
  ComfyUI** (in the classic tab, **Pick** is enough). It is remembered by the file's fingerprint, so a file that changed
  since the test does not inherit it. Without a pick the card says 1.0, **not tested**.
- **Steps and CFG** are those your picked test rendered with, else the run's sample settings. The card says so when they
  belong to a separate sampling model or a distilled model, and it names no turbo LoRA for an already distilled one.
- With Wan 2.2's Lightning pair they are the pair's own 4 steps at CFG 1, which is what the trainer renders with, and
  the pair is named with its release folder. A sample LoRA's strength is given when it is not 1.0.
- A test run on a vast.ai instance gives its steps and CFG only; the turbo and sample LoRAs come from the run's own
  settings.
- **Trigger word:** a LoRA Isolation run that read its class word from the captions gets no trigger word in the card,
  with a note, because the saved settings hold only the plain trigger.
- The card holds no folder paths, prompts or scores.
- Only files this app wrote are overwritten. A card that cannot be written never fails the copy.
- After you switch it off, cards already there are left as they are.
- The card has not been tried with a real ComfyUI or LoRA manager yet.

</details>

<details><summary>MOSS-Image's file layout</summary>

Each model's own section gives its file layout and how to use the LoRA (steps, CFG, which checkpoint). The rest of
this section is MOSS-Image's layout. ComfyUI runs it natively (`comfy/ldm/moss_image`, CLIP type `moss_image`). Both
the unfused checkpoints and ComfyUI's repacked fused-qkv files work: ComfyUI maps the `proj.q/k/v` LoRA keys onto
slices of the fused weight.

The file uses the generic ComfyUI key format (the same one ComfyUI's own MOSS-Image LoRAs use):

```
diffusion_model.layers.<n>.proj.<q|k|v|o|ffn_up_gate|ffn_down>.lora_down.weight
diffusion_model.layers.<n>.proj.<...>.lora_up.weight
diffusion_model.layers.<n>.proj.<...>.alpha
```

These names are identical in the diffusers checkpoint and ComfyUI's MOSS-Image model, so no key conversion is needed.

</details>

### Scoring likeness in ComfyUI

`comfyui/rulztrainer_likeness` is a ComfyUI node pack that scores any images against a person's references with the
trainer's own scoring code and defaults: face, gold face (AdaFace or FaceNet), body and overall on the normalized
scale, with the same face model choice (`face_model`) and the same second-face / small-face check, averaged over one
image, a batch or folders of images, with every image's own scores and an optional .xlsx or CSV export.

References can be shared or separate for face and body, as in the trainer. An optional set of base-model images sets
the 0 of the scale like the trainer's step-0 probe, and a trainer job folder can supply that run's exact scale.

Link the folder into ComfyUI's `custom_nodes` and load `workflows/RulzTrainer Likeness Scoring.json`; its
[README](comfyui/rulztrainer_likeness/README.md) covers installation and every input.

### Scoring likeness from the command line

`python -m rulztrainer.scorecli` (since 4.117.0) runs the same likeness scoring on the CPU, for another app to start
as a child process: RulZ Render uses it to score its pictures.

| Command | What it does |
|---|---|
| `check` | lists which model files are present (the InsightFace pack, the AdaFace second face, the body models) without loading anything |
| `download` | fetches the missing ones |
| `score --request REQ.json --out RESULT.json` | scores the pictures of a JSON request (references, pictures, groups, optional base-model pictures that set the 0 of the scale) and writes the result file |

- `score` never downloads and never touches a GPU.
- Progress and errors are one JSON line each on stdout, prefixed `@rulz-score `.
- The exit code is 0 when done, 2 after an error, 3 when `--watch-stdin` finds stdin closed.
- A picture with no face score gets no overall score, never the body score alone.
- The full description is in [docs/score-contract.md](docs/score-contract.md).

## VRAM guidance (16 GB cards)

| Setting | Recommendation |
|---|---|
| Gradient checkpointing | on |
| Batch size | 1 (use gradient accumulation instead) |
| Optimizer | `adamw8bit`; the box below lists the others |
| Resolution | 1024 |
| Text encoder device | `auto` (spreads over all GPUs + CPU during caching only) |
| Max caption tokens | 512 to 1024 unless you train on very long prompts |

<details><summary>Other optimizers</summary>

- **`automagic3` / `automagic5`**: self-tuning lr, ported from ai-toolkit; 1 byte of state per weight. Automagic 5 is
  experimental and not raced yet.
- **`keel5` / `keel5_fb`**: Automagic 5 plus identity mechanisms for character LoRAs, `keel5_fb` for the face and the
  body alike; not raced yet. The first Keel, on the removed Automagic 4, was ahead on FaceNet in races on Krea 2 and
  Qwen-Image 2.1, see the test results.
- **`keel3` / `keel3_fb`**: the same on Automagic 3's lr controller; not raced yet.
- **`muon`**: orthogonalized momentum at AdamW's learning rates, Fizgig's default since Nov 2026; one fp32 state per
  weight; level with adamw8bit on Qwen-Image 2.1 at twice the step time.
- **`normuon`**: Muon with each row's step evened out; experimental, untested.
- **`came`**: Adafactor-style factored statistics plus a confidence-guided first moment; LoRA, LoKr, OFT and DeLoRA.
  Steps run larger than AdamW's at the same rate, so use about 5e-5; untested on a real model.

</details>

For MOSS-Image: the DiT in bf16 is about 10 GB. The text encoder is about 18 GB in bf16, so it is loaded only for
caching with `device_map="auto"`; set `text_encoder_quant` to `int8`, `int8_convrot` or `nvfp4` if you want it on a
single GPU.

<details><summary>Since 3.18.0: quantized text encoders, block swap and PAN 2 captions</summary>

A quantized text encoder runs weight-only, as ComfyUI runs it: the weights are int8 / FP4, the activations stay bf16.

Before 3.18.0 every family but MiniMax H3 also quantized the activations (W8A8, or FP4 on an RTX 50 card), which moved
the cached features a few percent away from what ComfyUI computes; so the first run after updating encodes the
captions again (the cache files gained `_wo` in their names).

Block swap now quantizes a bf16 transformer on the training GPU, block by block, instead of on the CPU (minutes for
the 29-33B models), and the FLUX.2 Klein 9B / FLUX 3 Klein text encoders are built only as deep as the layers they are
read at (27 and 32 of 36: about 3.5 / 0.8 GB less).

PAN 2 encodes up to its own 1536 caption tokens when `max_token_length` is left at 1024 (its released negative is
about 1480 tokens and was cut before).

</details>

### Selective checkpointing (`checkpoint_keep_blocks`)

Gradient checkpointing stores only each block's input and runs the block's forward a second time during the backward.
Blocks that fit in spare GPU memory can keep their activations instead and skip that recompute: the results are
bit-identical, only speed and memory change.

`checkpoint_keep_blocks: -1` (the default) measures one forward and backward of the largest training bucket before the
first step, with one and with three blocks kept, and keeps as many of the last trained blocks as the free memory
allows, minus a margin (1.5 GB or 8% of the card, 1.5 GB more with the identity loss).

Each GPU of a model split chooses for its own blocks. `0` checkpoints every block (the previous behavior), `N` keeps N
blocks. If a step still runs out of memory the kept blocks are halved and the step reruns; if the allocator has to
retry, the earliest kept block on that GPU goes.

<details><summary>Measured gain</summary>

Measured, 20 steps at 1 MP, seconds per step without and with auto:

| run | every block checkpointed | auto | change |
|---|---|---|---|
| MOSS-Image int8, one 16 GB card | 6.70 | 6.43 (6 of 42 blocks kept) | -4% |
| Krea 2 int8, split over two 16 GB cards | 9.87 | 9.68-9.88 (7 of 28) | 0-2%, within noise |
| Krea 2 nvfp4, one 16 GB card | 8.31 | 8.37 (1 of 28) | none |

The gain is small on 16 GB cards: there is little spare memory, and with int8/nvfp4 the forward a kept block skips is
cheap next to its bf16 backward. On a 32 GB RTX 5090 (Krea 2 Raw int8_convrot, rank 32, 1 MP, compiled, `int8`
backward) auto kept 13 of 28 blocks: 1.141 s per step against 1.298 s with every block checkpointed (-12%).

</details>

<details><summary>The count is checked before training (since 4.11.0)</summary>

**The count is checked before training (since 4.11.0).** The count comes from two measured points (one and three
blocks kept), so anything above three is an extrapolation.

When it is above three, the trainer runs that count for real before the first step (two forward and backward passes
back to back) and steps it down, by halving the distance to the highest count known to fit, for at most three rounds,
if a pass runs out of memory, makes the allocator retry, or leaves less than max(0.5 GB, 2% of the card) free. It
never raises the count.

The log line then ends with `verified: 20 -> 11`. It matters most with `activation_offload`, which makes the measured
slope read too low: measured on the 5090 with the rank-64 Keel config above and offload on, the old calibration picked
20 blocks, step 1 ran out of memory and the run went on with 9 (1.315 s per step); now it verifies 11 and runs at
1.213 s with the batched Keel gauge.

Without offload the predicted 12 passed at once. The check costs up to six extra passes at start and none when the
count is three or fewer.

</details>

<details><summary>Memory for samples and probes after training steps</summary>

**Memory for samples and probes after training steps.** The activations a step frees stay reserved by PyTorch's
allocator, and with its default segments they are cut into hundreds of pieces by small tensors that live on, so a
large sample or probe could run out of memory after the first steps although the same image rendered before training
(measured, Krea 2 on Windows: 3.9 GB cached in 784 segments, the largest free piece 0.19 GB).

On Linux the trainer runs the allocator with `expandable_segments:True` (unless `PYTORCH_ALLOC_CONF` /
`PYTORCH_CUDA_ALLOC_CONF` is set), where freed memory stays one piece; before every sample and probe round it drops
the finished step's gradients and returns the cached memory.

Measured on Linux: the probe after two training steps starts at 8.40 GB allocated / 8.52 GB reserved, the one before
training at 8.28 / 8.29 GB. The Windows CUDA driver has no expandable segments; there only the cleanup applies.

</details>

### Activation offloading (`activation_offload`, experimental)

`activation_offload: true` moves the saved inputs of checkpointed blocks to system RAM until the backward needs them.
The GPU memory it frees goes to more kept blocks or fewer swapped ones. It needs gradient checkpointing.

<details><summary>How it works</summary>

A checkpointed block keeps only its inputs for the backward, but every checkpointed block's inputs stay on the GPU
from its forward until the backward reaches it: about tokens x hidden x 2 bytes each, roughly 0.8 GB over MiniMax H3's
50 blocks at 1 MP and 3 GB at 4 MP (estimates, not measured).

`activation_offload: true` copies them to pinned RAM on a side CUDA stream as the forward saves them and gives their
GPU memory back once the copy is done; in the backward each block's inputs are copied back just before its
recomputation, the next two streaming in while it runs.

Only tensors that need a gradient and hold 1 MB or more move (the hidden states, not the rotary tables and timestep
vectors every block shares). The freed memory goes to `checkpoint_keep_blocks: -1`, which measures with it on, or lets
`block_swap` swap fewer blocks. It costs the same bytes over the PCIe link twice per step, next to block swap's own
traffic.

The log reports how much went to RAM in steps 1 and 3 and how much RAM is page-locked for it, and again when a later
step needs more.

How: torch's non-reentrant checkpoint saves a block's inputs before it installs its own hooks for the block's insides,
so saved-tensor hooks around the `checkpoint()` call (`checkpointing.checkpointed`, used by every model family) see
exactly those inputs; unlike torch's `save_on_cpu` the copy out does not stop the CPU until it is two blocks ahead of
the copies. After OneTrainer's activation offloading. Needs gradient checkpointing.

With `checkpoint_save_attention` on as well, the kept attention outputs stay on the GPU and only the blocks' inputs go
to RAM. A compiled block then also shows the hooks its trained LoRA matrices. Those stay on the GPU anyway, so they are
left out. Before, each matrix of 1 MB or more was copied to RAM and back every step, for nothing. Tested on the CPU; the
transfers this saves are not measured on a GPU.

</details>

<details><summary>How much GPU memory waits for the copies</summary>

The CPU queues the work and runs ahead of the GPU, and an input's GPU memory is free only once its copy has run.

- **Copies to RAM.** The CPU waits before a block until all but the last two blocks' copies have run. Without that, as
  many inputs stayed on the GPU as the CPU was blocks ahead, and the peak depended on how far that was.
- **Copies back.** They take their memory from the pool the blocks' own work uses, as block swap's copies do, so it is
  free again as soon as the block is done with it. Before, it came from a pool only the copying could use, and stayed
  taken until the GPU had caught up.
- Inputs that wait in ordinary RAM (below) still come back the old way.
- In a simulation with a GPU that runs as late as it can, one step over 20 checkpointed blocks held 46 pieces of memory
  the size of an input. Now it holds 11, for 6 blocks as for 50 (without the option: 26).
- The order of the copies is tested on the CPU with that simulation. **This has not run on a GPU**: the memory it saves
  and its effect on the step time are not measured. After OneTrainer (#1649), which waits at two blocks too.

</details>

<details><summary>How much RAM it page-locks, and what happens when there is too little</summary>

- **Packed into slabs.** PyTorch's pinned-memory allocator rounds every allocation up to the next power of two, so
  inputs pinned one by one took up to twice their size, which the log did not count.
  - They are now packed into slabs, as block swap's weights are. For MiniMax H3 clips of 12,583 tokens (129 MB per
    block, 50 blocks) that is 7.25 GB instead of 12.5 GB for 6.3 GB of inputs, and for Krea 2 at 1 MP 1.4 GB instead
    of 1.75 GB (computed from the tensor sizes, not measured on a machine).
  - The slabs are kept for the whole run. A slab is only written again once nothing saved in it is needed any more; a
    step that needs more (a larger bucket, fewer kept blocks) adds slabs. After AkaneTendo25's musubi-tuner (b1d4131).
- **Too little RAM does not end the run.** Each is logged once per GPU:
  - RAM is page-locked only while 4 GB stays free after it (the same head-room as block swap). Without that, or when
    page-locking fails, further inputs wait in ordinary RAM: the copies are slower.
  - With less than 1 GB left after that, the inputs that do not fit stay on the GPU, as without the option, and take
    GPU memory.
- The packing, the fallbacks and the restored values are tested on the CPU with a stand-in for the allocator; this
  version has not run on a GPU yet. The measurements below are from the version before it.

</details>

<details><summary>Measured on an RTX 5090</summary>

Measured on an RTX 5090 (PCIe 5.0 x16), Krea 2 Raw int8_convrot, 1 MP, compiled, `int8` backward, 60 steps (mean of
the steady steps; same loss within run-to-run noise):

| run | without | with offload |
|---|---|---|
| rank 32, adamw8bit, every block checkpointed | 1.298 s, 17.6 GB | 1.293 s, 16.7 GB (1.43 GB per step to RAM) |
| rank 32, adamw8bit, auto kept blocks | 1.141 s (13 kept) | 1.101 s (16 kept, -3.5%) |
| rank 64, Keel, auto kept blocks (4.11.0) | 1.200 s (12 kept) | 1.213 s (11 kept) |

So it costs no speed, and it pays where the memory it frees turns into kept blocks; with the rank-64 Keel config it
does not. Not measured on 16 GB cards, where it could save swapping a block or two: compare with a run without it.

</details>

### Keep attention outputs (`checkpoint_save_attention`, experimental)

With gradient checkpointing, `checkpoint_save_attention: true` keeps each checkpointed DiT block's attention kernel
outputs using PyTorch selective activation checkpointing, so the backward recompute skips attention. Everything else
is recomputed and gradients are exactly the same. It costs about tokens x hidden x 2 bytes per checkpointed block,
plus a small logsumexp.

Auto kept-block measurement (`checkpoint_keep_blocks: -1`) includes this memory. With `torch.compile`, each block gets
a second compiled graph, so the first steps compile longer. Block-swapped blocks use plain checkpointing, compiled or
not. This setting needs gradient checkpointing and does not support SDXL. It is opt-in and experimental.

With `activation_offload` on too, the attention outputs stay on the GPU, the blocks' inputs go to RAM, and the
gradients are still the same.

Two combinations ended a run at its first step when the blocks were not compiled. Both are fixed, tested on the CPU
and not run on a GPU:

- With `activation_offload`, on PyTorch 2.16.
- With two or more blocks in `block_swap`, on PyTorch 2.13 and newer. On older versions the swapped blocks kept their
  attention outputs; now they recompute attention there too, with the same gradients and less GPU memory.

<details><summary>Measured, and when to turn it on</summary>

Measured in 4.8.0 on an RTX 5090, Krea 2 Raw int8_convrot, rank 32, batch 1, torch.compile on, one run each, same
seed; the step time is the steady time per step near the end of the run:

| Resolution | Kept blocks | Off | On | Peak VRAM off / on |
|---|---|---|---|---|
| 1 MP (4157 tokens) | auto (13 off, 12 on, of 28) | 1.43 s | 1.43 s | |
| 1 MP | 0 (every block checkpointed) | 1.59 s | 1.55 s (-2.5%) | 16.5 / 17.8 GB |
| 2 MP | 0 | 3.61 s | 3.40 s (-5.8%) | 19.1 / 21.7 GB |

The losses matched at every step. The gain grows with the image size, because attention's share of a block grows with
the token count. With `checkpoint_keep_blocks: -1` on a card with spare memory it gained nothing at 1 MP: the extra
memory cost one kept block, which used up the time saved. So turn it on when most blocks are checkpointed (a large
model, a 16 GB card, 2 MP and up), not by default.

</details>

### Feed-forward chunk tokens (`ffn_chunk_rows`, experimental)

For the MiniMax H3 models only: runs each block's feed-forward N tokens at a time to lower the peak memory, at the
cost of one more pass of the feed-forward per step. Not measured on a GPU.

<details><summary>How it works, and where it does not apply</summary>

The MiniMax H3 models only (MiniMax H3, P-H3-Image and MiniMax-H3-Image), since 4.158.0.

A block's feed-forward makes the largest temporaries of the block: its first layer's output is two halves of 14336 per
token, about 1.2 GB at 10k tokens and 4 GB on a long clip in bf16, and the backward's recomputation keeps them for the
whole sequence until the layer's backward is done.

`ffn_chunk_rows: N` (0 = off, else 256 to 65536; 2048 is a start) runs each main block's feed-forward N tokens at a
time, each piece in its own non-reentrant checkpoint inside the block's own, so only one piece's temporaries are alive
at a time in the forward and in the backward.

Rows are independent, so the result is the same (nvfp4 layers on the FP4 path scale each piece by its own largest
value, a small difference); it costs one more pass of the feed-forward per step.

Not in compiled blocks (torch.compile traces the block whole), not in block-swapped blocks (their weights are back in
RAM by the time a piece is recomputed; the log says how many ran whole), and not while Keel's face gain or Hull's
region gains read the layer's tokens.

Inputs of N tokens or fewer, and passes without gradients (samples, probes), run whole. Ported from AkaneTendo25's
musubi-tuner (`--h3_swiglu_chunk_rows` with `MUSUBI_TUNER_H3_SWIGLU_CHUNK_RECOMPUTE=1`). Not measured on a GPU:
compare the step time and peak VRAM against a run without it.

</details>

### Block swap (`block_swap`)

For a card the model does not fit, after musubi-tuner's block swap. `block_swap: N` keeps the frozen weights of the
first N DiT blocks in system RAM (pinned) and streams each block's weights to the GPU just before it runs: the int8 or
nvfp4 data, scales, biases and norms.

The next block is copied in on a side CUDA stream while the current one computes. Frozen weights never change, so
nothing is copied back. The LoRA adapters, the rest of the model and the activations stay on the GPU.

- **Limits.** Single GPU only (`model_split` spreads blocks over GPUs instead). Not with data parallel or a fine-tune.
  torch.compile is turned off unless `block_swap_compile` is on. A sampling model swapped in and out keeps the split.
  The *Block swap* field is on the Train tab's memory section.

<details><summary>Pinned RAM: when, how much, and slabs</summary>

- **Pinned only when RAM allows (since 4.7.0).** Pinned memory cannot be paged out, so the blocks are pinned only when
  the RAM they newly take plus 4 GB stays free; otherwise, or when pinning fails part way, they stay in ordinary
  memory (copies to the GPU are slower) and the log says so with the numbers. The start line shows how much was
  pinned, and since 4.158.0 the page-locked RAM that took.
- **Packed into slabs (since 4.158.0).** PyTorch's pinned-memory allocator rounds every allocation up to the next
  power of two, and the large DiTs' weights sit just above one: MiniMax H3's int8 block is 385 MB in four layers that,
  each pinned on its own, took 604 MB, 57% more page-locked RAM than the weights, which neither the RAM check nor the
  log counted.
  - The weights are now packed block by block into slabs of 1 GiB and smaller powers of two, so the allocator rounds
    nothing: about 4% more than the weights for 10 to 49 H3 int8 blocks, 3 to 9% for int8 and bf16 in general, 1 to 4%
    for nvfp4 (computed from the tensor sizes, not measured on a machine).
  - The RAM check counts the slabs, and a block whose slab could not be pinned keeps the older pageable path. After
    AkaneTendo25's musubi-tuner (1ec9888).

</details>

<details><summary>Why it needs gradient checkpointing, and how many blocks are on the GPU</summary>

- **Why it needs gradient checkpointing.** In training it relies on checkpointing: a checkpointed block keeps no
  weights for its backward, its recomputation streams them in again, and they go once that block's backward is done.
  The swapped blocks are therefore never among the blocks that keep their activations.
- **Two blocks at most.** At most two swapped blocks' weights are on the GPU at a time. The CPU waits rather than
  queue copies far ahead of the GPU, and a recomputation that stops early still releases its block.

</details>

<details><summary>Measured on a 16 GB card</summary>

- **Measured.** Krea 2 int8 on the 16 GB RTX 4060 Ti, 0.25 MP, 14 of 28 blocks swapped (3.4 GB in pinned RAM), every
  block checkpointed:

  | | Model on the GPU | Training-step peak | Step time |
  |---|---|---|---|
  | No swap | 9.17 GB | 10.81 GB | 2.2-2.8 s |
  | `block_swap: 14` | 5.74 GB | 7.66 GB | 2.6 s |

  The loss matches the unswapped run. The transfers mostly hide behind the blocks' compute on this PCIe link; a slower
  link or a smaller per-block compute shows more of them.

</details>

<details><summary>The wizard's plan: the estimate</summary>

- **The wizard's plan counts the adapter.** The wizard picks N from the model's size, a flat 4.5 GB for a step's
  memory, and what the run's adapter holds beyond a default one.
  - The flat allowance was set for a rank-16 LoRA on the family's default layers with AdamW and the weight average; a
    bigger adapter keeps more on the GPU (its weights, their gradients, the optimizer's state and the average's copy),
    and the plan now swaps more blocks for it and says so in its reason ("counting 2.8 GB more for the LoKr (factor
    8), ...").
  - Counted for the layers the run would wrap (`lora_targets`, `lora_blocks`), the adapter type and size, DoRA, the
    optimizer and the weight average. Examples on Krea 2: rank 64 with AdamW 3.4 GB more, LoKr factor 8 with AdamW 2.8
    GB, rank 32 with adamw8bit 0.5 GB.
  - A race counts its largest configuration (one is on the GPU at a time, and a row may change the adapter). When even
    the most blocks it may swap do not make room, the reason says the fit is tight.
  - After Fizgig's fix of the same gap (it planned for the frozen model alone, and a LoKr run on a 16 GB card went
    past its memory). **These are counts of tensors, not measurements:** activations and DoRA's working memory are not
    in them, and no run here has compared the plan with a card's real peak.
  - Out-of-memory recovery's own steps are unchanged.
- **The estimate counts the 2 blocks in flight (4.1.1).** Block swap streams the block that runs and the next one into
  the GPU, so swapping N blocks frees N - 2 blocks' weights at a step's peak, not N.
  - The estimate (and MiniMax H3's own count) gave every swapped block's weights back, so a card a little short got
    1-2 swapped blocks that freed nothing. It now plans 2 more than before; the plan from your own runs already
    counted them. After Fizgig found its own planner making the same mistake.
  - A count, not a measurement.

</details>

<details><summary>The wizard's plan: from your own runs (3.22.0)</summary>

- **The wizard plans from your own runs where it can (3.22.0).** Every finished run now leaves a row in a small local
  record (`output/_vram_measured.json`): the settings that decide memory and what the run measured.
  - When the form's settings match a finished run of yours, the wizard picks the block swap count from that run
    instead of from the count above, and its reason says so: "measured on your run 'portrait_a': a step took 11.8 GB
    at 8 blocks swapped (its 13.6 GB peak includes the 6 blocks it kept in spare memory); adjusted for 4 fewer blocks
    swapped (...), 4 blocks' frozen weights (1.8 GB) wait in system RAM ...".
  - With a record but no matching run the reason ends "estimated (no comparable finished run of yours yet)". With no
    record at all, the wizard is exactly what it was.
  - **What is measured.** Not simply the run's peak.
    - With gradient checkpointing and *Kept blocks* on auto (the default), the trainer fills the card's spare memory
      on purpose: at the start it measures one training step on the largest picture and keeps as many blocks'
      activations as fit, so every run's peak ends up near the card's size whatever its settings.
    - The plan uses that start-of-run measurement itself (the step with one block kept), plus whatever the run's peak
      later went over what the measurement expected (the identity loss, samples, probes, the optimizer's state).
    - New runs save these figures in `status.json` (`checkpoint_memory`, `gpu_total_gb`, `block_gb`); for older runs
      they are read from the *Checkpointing* and *Block swap* lines of `train.log`, which are rounded, so 0.5 GB is
      added.
    - A run with a fixed number of kept blocks, or without checkpointing, did not fill the card: its peak is used as
      it is.
  - **Which runs count.** Runs that finished without an error, trained at least 100 steps, ran at least one likeness
    probe if they had probes, and, with resolution step-up, reached their highest resolution. Failed runs, runs that
    were killed, and short test runs are left out.
  - **Which runs match.** The same model family, model source and file format, quantization, largest training
    resolution, batch size, gradient checkpointing, clip length, and whether the identity loss, the alignment losses,
    LoRA Isolation, activation offload and reward fine-tuning are on; one GPU, not a fine-tune. Sample and probe
    sizes, the sampling model and the photos' aspect ratios are **not** compared.
  - **What is adjusted, and what is still estimated.** A matching run made with another block swap count or adapter is
    adjusted: by the weights of the blocks in between (each block's real size where the run kept it, else the
    estimate's size, which can be well off: 0.48 GB a block for Krea 2 int8 against 0.24 GB held) and by the
    difference of the two adapters' counted sizes (the count above).
    - A run that would need more than 4 GB of adjusting is not used. The plan is the fewest blocks that leave free
      what the trainer itself leaves (1.5 GB or 8% of the card, 1.5 GB more with the identity loss) plus 0.5 GB;
      blocks kept in spare memory are not planned for.
    - When several runs match, the newest five are weighed and the one that needs the most is used. The reason warns
      when the measured run's peak came within 1 GB of its card.
  - **Past runs.** `python -m rulztrainer.measured` adds the finished runs under `output/` to the record; `--dry-run`
    lists what would be kept and why the others are left out, without writing; `--fresh` starts from an empty record;
    `--card-gb 16` gives the card's size for runs that did not save it; another folder of job folders can be named as
    the first argument.
    - The record is per install: runs made on a rented instance are in that instance's record. Deleting the file
      returns the wizard to the estimate.
  - **Not yet checked on a GPU.** The lookup has only been checked against faked and saved run files (status files,
    logs, job folders): no training run has been planned from a measurement yet, and the two figures a new run saves
    at its start and end have not been written by a real run. Compare the first measured pick with the run's own
    *Checkpointing* log line before relying on it.

</details>

<details><summary>Compile with block swap (block_swap_compile, experimental)</summary>

- **Compile with block swap (`block_swap_compile`, experimental).** `block.compile()` compiles a block's whole call,
  its hooks included, so dynamo would trace block swap's streaming (CUDA streams, events, weights swapped in and out);
  that is why block swap turns compile off.
  - With `block_swap_compile: true` the swapped blocks compile their forward only and the swap hooks run eagerly
    around it, as OneTrainer compiles its offloaded blocks; the other blocks compile as usual. It could bring
    compile's 12-26% to runs that swap, such as H3 and P-H3 on one card, but the faster compute also leaves less time
    to hide the transfers.
  - Measured on an RTX 5090 (PCIe 5.0 x16), Krea 2 Raw int8_convrot, 14 of 28 blocks swapped, 1 MP, every block
    checkpointed, 60 steps: 1.458 s per step without it, 1.312 s with it (-10%), as fast as no swap at all (1.298 s)
    with 5.7 GB less (11.9 GB), the loss the same within rounding.
  - The copies took 17% of the kernel time and ran behind the compute. Not yet measured on a 16 GB card, whose
    narrower link (x8) leaves less room to hide them, or over a long run with several bucket shapes: check the compile
    report for recompiles there.

</details>

## torch.compile (`compile_model`)

`compile_model: auto` (the default) compiles the DiT blocks for runs with at least 100 steps to go, on a GPU with
triton installed; `true` always compiles, `false` never. Inductor fuses the elementwise work between the matrix
multiplies (norms, RoPE, modulation, gates, residuals) into fewer kernels. Measured on the RTX 5060 Ti at 1 MP, 20
steps, every block checkpointed:

| model | eager | compiled | warm-up (first steps) |
|---|---|---|---|
| MOSS-Image, int8_convrot | 6.61 s/step | **4.90 s/step (-26%)** | 25 s |
| Krea 2, nvfp4 (native FP4) | 8.77 s/step | **7.74 s/step (-12%)** | 36 s |
| Krea 2, nvfp4, cuDNN attention, 15-image set, 45 steps (median of steps 21-45) | 7.33 s/step | **6.09-6.22 s/step (-15 to -17%)** | 36 s (160 s with a cold inductor cache) |

<details><summary>Recompile limits, two GPUs and graph breaks</summary>

Dynamo's settings are thread-local in torch 2.12+, so the raised recompile limits are applied in every thread that
runs a block (autograd's recompute thread, the data-parallel workers).

Measured, that changed nothing here: the per-block graphs use dynamic shapes, and the compile stats show 0 recompiles
over 45 steps and 15 caption lengths, so no limit was ever reached (`RULZ_COMPILE_THREAD_LIMITS=0` runs with torch's
own limits in the other threads, for measuring).

In data parallel over the 5060 Ti and a 4060 Ti (2 images per step) the gain was larger for MOSS-Image: 7.30 -> 4.79
s/step (-34%), and 12.74 -> 11.81 s/step (-7%) for Krea 2 (see [Using two GPUs](#using-two-gpus)). Losses match to
bf16 noise.

The quantized Linears' triton kernels stay opaque to dynamo (a graph break at each), which still leaves 19-29 graphs
per model; the limits on recompiles are raised so no block silently drops back to eager, and dynamo's warnings go to
`train.log`. The log reports frames, graphs and graph breaks after 5 steps and at the end.

With `auto`, a block that fails to compile runs uncompiled instead of stopping the run.

A profile of the compiled steps puts attention at 42-50% and the matrix multiplies at 31-38% of the GPU time; the
fused kernels are about 10%, so removing the graph breaks (custom ops for the quantized Linears) could gain a few
percent at most and is not done.

</details>

<details><summary>Compile cache (compile_cache, default auto)</summary>

**Compile cache (`compile_cache`, default `auto`).** torch's on-disk caches already keep compiled kernels between runs
on one machine; a fresh machine (a new vast.ai rental) starts cold.

With `auto` a compiled run also saves torch's "Mega-Cache" of every compile artifact to `<models_dir>/.rulz_compile/`
after 5 steps and at the end, one file per torch / triton / GPU model / Python / operating system, and loads a
matching file (from there or from `models/bucket/.rulz_compile/`) before the blocks compile.

A file another torch, triton, GPU, Python or operating system made is skipped; when none matches, the log names the
files it found. Set a folder, or `off`.

Measured on the RTX 5060 Ti, Qwen-Image 2.1 int8 at 768x768, compile to the end of step 5, with emptied inductor and
triton cache folders for the "new machine" runs (Linux: WSL Ubuntu 24.04, same card, torch, triton and Python; every
run listed):

| start | Windows | Linux |
|---|---|---|
| new machine, no file | 82 s | 53 s, 52 s, 58 s |
| new machine, with the file | **32 s** | **37 s, 30 s, 36 s** |
| same machine, warm caches | 30 s | 44 s, 30 s |
| Linux, with the file a Windows PC made | - | 51 s (no gain) |

The file is 16-18 MB. The file changes neither step time nor loss (2.06 s per step on Windows, 2.13-2.14 s on Linux,
loss 0.2519 in every run). A file only helps where it was made: torch's cache keys hash its own binaries, which differ
per operating system and Python version, so before the names carried them a Windows file loaded on Linux without error
and compiled as long as cold. For vast.ai, upload a file a rental made.

</details>

<details><summary>Profiling a step, and reading bench timings</summary>

`RULZ_PROFILE_STEP=N` writes such a profile of step N (`profile_step_N.txt` in the job folder), and `scripts/bench.py`
runs the short timing runs used here (it waits for idle GPUs).

Since 4.11.0 the profile no longer counts the optimizer's own range (`Optimizer.step#...`, which spans its kernels) as
a kernel, which hid that much idle time, and files the fused `int8` backward kernel under matmul.

Two things to know when reading bench timings: the first pass over the pictures is slower with cuDNN attention, which
builds a plan for each new caption length (on an RTX 5090 about 11 of the first 42 steps took 1.4 s longer, none after
that), so compare steady steps or long runs; and a wizard config with `compile_model: auto` does not compile a run
under 100 steps, so pass `--set compile_model=true`.

</details>

<details><summary>Peak RAM and memory snapshots</summary>

**Peak RAM and memory snapshots** (after OneTrainer). Every run samples its own private RAM twice a second (Linux:
`RssAnon`, so pinned buffers and block swap's copies count but not the page cache or memory-mapped model files;
Windows: private bytes) and logs the peak at the end; `status.json` carries it as `peak_ram` (GB).

The RAM advice for block swap above was estimated; this measures it. `RULZ_MEMORY_SNAPSHOT_STEP=N` records every CUDA
allocation of step N with its Python stack and writes `memory_snapshot_step_N.pickle` to the job folder (`_oom` added
when that step ran out of memory), to open on https://pytorch.org/memory_viz.

Recording slows that step.

</details>

## Check run: the untested features on a real model (`rulztrainer.checkrun`)

**New in 3.21.0.** Several features here were released after unit tests on the CPU only (this README says so where it
describes them). The check run turns trying them on a real model into one step: it queues a set of short training
runs, each switching on one such feature, and afterwards reads the job folders and writes a pass / fail table.

**The check run itself has not been run on a real model yet.** It was built and tested with made-up job folders on the
CPU, so its first real use also tests the check run: read a failed case's checks before taking its word.

```bash
python -m rulztrainer.checkrun --list                                # the cases, what each sets, needs and is checked for
python -m rulztrainer.checkrun queue --config my_run.yaml --dry-run  # the plan on your config; nothing is queued
python -m rulztrainer.checkrun queue --config my_run.yaml            # add the runs to the WebUI's queue
python -m rulztrainer.checkrun report                                # the table of the newest check run
```

It starts nothing itself. `queue` adds the runs to the WebUI's own training queue (Monitor tab), and the WebUI starts
them one after another, so keep it open; if the queue shows paused, press Resume or queue with `--resume`. Each run is
30 steps by default (`--steps`), so the time goes into loading the model once per run.

**The base config** (`--config`) is a config that already trains on that machine: its model, dataset and output folder
(a `config.yaml` from a job folder works). Every run is that config made short and plain, plus the settings of its one
case.

Short and plain means: the step count, one save and one sample at the end, no probes, no race, no resume, no
fine-tune, no compile, no training maps, sweeps or held-out photos, no regularisation folder or LoRA Isolation, and
two settings for the sake of the comparison:

- `checkpoint_keep_blocks: 0`: its default fills the free GPU memory with kept activations, which would put every
  run's peak VRAM at the card's size and make two runs impossible to compare;
- `oom_retries: 0`: a run that runs out of memory would otherwise be started again by the WebUI with more block swap
  and pass on settings its case never planned (the `oom_recovery` case sets it back to 3).

The dry run lists every setting it changes and its value before. `--set key=value` changes the base config first.

<details><summary>The cases, and what each one needs</summary>

| Case | Switches on | Needs |
| --- | --- | --- |
| `baseline` | nothing: the short plain run itself. The other runs' peak VRAM and step time are shown beside it, and when it fails the base config is what to fix first | |
| `reg_dir` | the [regularisation dataset](#regularisation-dataset-reg_dir) | `--reg-dir`, or `reg_dir` in the base config |
| `block_swap_rank64` | [block swap](#block-swap-block_swap) at the count the wizard's memory plan gives a rank-64 LoRA, which counts the adapter | `--vram` |
| `block_swap_lokr` | the same for a LoKr (factor 8) | `--vram` |
| `block_swap_compile` | `block_swap_compile` with `compile_model: true`, on at least 4 swapped blocks | triton on that machine |
| `activation_offload` | [activation offloading](#activation-offloading-activation_offload-experimental) | |
| `checkpoint_save_attention` | [keep attention outputs](#keep-attention-outputs-checkpoint_save_attention-experimental) | |
| `normuon` | `optimizer: normuon` | |
| `oft_scaled_lr` | `oft_scaled_lr` on OFT blocks of 64, with `optimizer: adamw` (the self-tuning optimizers ignore it) | |
| `boft` | `network_type: boft` with `boft_stages: 2` (log: "BOFT block 32, 2 stages"; the step time and peak VRAM against the baseline are in the notes) | |
| `oom_recovery` | [out-of-memory recovery](#when-something-goes-wrong): the run starts without gradient checkpointing so that it runs out of GPU memory, and the WebUI should start it again with it on | a card that holds the model without block swap |
| `face_antelopev2` | likeness probes scored with `face_model: antelopev2` | `face_refs` in the base config |
| `body_smplx_ratio` | `body_score: smplx_ratio` | `body_refs`, and NLF's model in `models/nlf` |
| `relay_race_pick` | a relay race of two seeds over two rounds with `race_pick`; each round waits a minute for a pick on the Monitor, then the highest score leads, so it also finishes unattended | `face_refs` or `body_refs` |
| `h3_image_likeness` | the *H3 Image likeness* recipe of the Train tab | a MiniMax-H3-Image base config |
| `h3_ffn_chunk_rows` | [feed-forward chunk tokens](#feed-forward-chunk-tokens-ffn_chunk_rows-experimental) at 2048 (step time and peak VRAM beside the baseline's) | a MiniMax H3, P-H3-Image or MiniMax-H3-Image base config |
| `h3_audio_preservation` | [audio preservation](#audio-preservation-audio_preservation_weight-experimental) at 0.1, every step | a MiniMax H3 base config with pictures or silent clips |
| `run_report` | `run_report` | matplotlib |
| `psoft`, `hra` | `network_type: psoft` at rank 16; `network_type: hra` | |
| `oftlora`, `oftlokr`, `loralokr`, `oftloralokr` | the combined adapter types: two or three kinds trained together, saved as one file | |
| `zimage_turbo_lora` | a rank-16 LoRA on Z-Image Turbo under its training adapter | a Z-Image base config |
| `anima_turbo_previews` | a rank-16 LoRA on Anima Base with previews on Anima Turbo | an Anima base config |
| `wan22_5b_stills`, `wan22_5b_clips` | short runs on still images and on clips | a Wan 2.2 TI2V-5B base config (clips: video files) |
| `wan22_14b_stills`, `wan22_14b_clips` | the same on both T2V experts | a Wan 2.2 T2V-A14B base config (clips: video files) |
| `wan22_14b_i2v_clips` | clips with their first frame as the start picture | a Wan 2.2 I2V-A14B base config and video files |
| `ltx23_stills`, `ltx23_clips_audio` | still images; clips with sound | an LTX-2.3 base config (clips: video files with sound) |
| `ltx25_stills`, `ltx25_clips_audio` | the same on LTX-2.5 | an LTX-2.5 base config (clips: video files with sound) |
| `h3_clips_audio`, `h3_recordings` | clips trained with their sound; sound recordings with no video | a MiniMax H3 base config (clips with sound, or recordings) |
| `fibo2_edit` | FIBO 2.0 [edit training](#edit-training-since-4220) on a synthetic colorize set; read it with `edit-check` afterwards | a FIBO 2.0 base config |

</details>

A case whose needs are not met is left out and the plan says why; so is a case whose settings the trainer's own checks
refuse with your base config (its message is shown). `--only a,b` and `--skip a,b` pick cases; a case that is read
beside the baseline brings the baseline along.

<details><summary>What counts as a pass</summary>

**What counts as a pass** is read from the files the run leaves in its job folder, nothing else:

- every run: `status.json` says it finished without an error at its last step, the loss is a finite number and no step
  was left out for non-finite gradients, the final LoRA was saved and the final sample was rendered;
- the feature: the line it writes to `train.log` (for example `Regularisation dataset: N pictures in ...`, or
  `Activation offload: N GB of block inputs sent to RAM` with N above 0), the `status.json` fields it sets, the files
  it writes (`race.json`, `oom_recovery.json`), and for the probe cases a record of the trained LoRA in
  `likeness.jsonl` measured with the face pack or body score asked for;
- the two block swap plan cases: the peak VRAM stays within the `--vram` the plan was made for (the card size is the
  driver's, in GiB, and the peak is converted to it), and the adapter holds no more than the plan counts. The plan's
  count is `runplan.adapter_gb` of the run minus the baseline's.
  - The measurement is the difference in peak VRAM, with the swapped blocks' weights that are off the GPU added back
    on both sides: the GB the block swap line logs, less the two blocks block swap keeps on the GPU at a time.
  - More than 1 GB over fails the case: the plan would then be too low on a card of that size.
  - Three limits of this measurement: the peak is the whole process's, so a baseline whose highest point was while
    loading hides an excess (the notes say so when the adapter measures far under the count); a run that encoded
    prompts first had the text encoder on the GPU, so its peak is not compared (queue the check run once more: the
    prompts are cached then); and a baseline on several GPUs is not compared.

</details>

<details><summary>The report: verdicts, files, exit status and job names</summary>

The table has each run's verdict, last step, average loss, peak VRAM (`peak_mem` in `status.json`: PyTorch's own count
of what the training process allocated, which is below what nvidia-smi shows) and seconds per step, with the failed
checks and the comparison with the baseline in the notes. The verdicts:

| Verdict | Meaning |
| --- | --- |
| pass | every check held |
| fail | the run failed, or a check of the feature did not hold; the notes name the check |
| not exercised | the run finished, but the feature never got to act: torch.compile without triton, an out-of-memory case that never ran out of memory |
| not finished | `status.json` has no end yet: still running or waiting, or the process was killed |
| not started | no job folder, or none with a `status.json` |
| skipped / refused | never queued: the plan's reason |

`report` prints the table and saves it as `report.md` and `report.json` beside the check run's manifest
(`output/_checkrun/<tag>/manifest.json`, written by `queue`: every case's job name, settings and what counts as a
pass). Its exit status is 0 when nothing failed, 1 with a failed case and 2 when runs have not finished.

Job names are `check_<tag>_<case>` (`--tag`, default the date and time); a tag that an earlier check run used is
refused, and a name that is running, waiting or whose folder already holds a run's files gets the next free one
(`..._001`, `..._002`), as the trainer never starts a run there.

</details>

**`--vram`** is the card size in GB the block swap is planned for; without it the card is asked through nvidia-smi. A
smaller number than the real card plans as for a smaller one (a 16 GB plan on a 24 GB card), which is how to try block
swap on a card that would not need it; the peak VRAM is then held against that number.

<details><summary>Check run on vast.ai</summary>

**On vast.ai:** `queue --fleet --vram 24` adds the runs to the [fleet](#several-instances-at-once-the-fleet)'s queue
instead, so they go to the first instance that falls idle (`--instance ID` for one, `--push FOLDER` to send a dataset
folder first, as `rulz_fleet.py queue add`).

The base config's paths are then the instance's, except those into a `--push` folder; a run naming other files or
folders of this computer (a reference file, a model file, the regularisation folder) is left out with their paths and
sizes listed, until you add `--upload-local-files` to send them (then the list is printed before the runs are queued,
and kept in the manifest).

Something has to look after the fleet's queue (the Fleet tab, or `rulz_fleet.py daemon`). The runs' logs and records
are fetched as they run and `report` reads them from `~/.rulz_vast/runs/<instance>/<job>`; LoRA files are not fetched,
so the report takes the final LoRA from `status.json`'s list of saved files.

Or run the check run on the instance itself (over ssh) with `queue` and `report` there. The out-of-memory case needs
that instance's WebUI to be the one that started the run, which it is either way.

</details>

What it does not do: judge quality (30 steps show that a feature runs, not that it helps), cover features with no log
line or file of their own to check (`likeness_best_min_kept`, `race_drop_drift` and `likeness_curriculum_framing` act
only once probes drift), or rent, stop or pay for anything.

## Layout

The training code is in `rulztrainer/`, the new web UI in `web/` with its server side in `rulztrainer/app/`, and the
classic UI in `webui.py`.

<details><summary>Files and folders</summary>

```
rulztrainer/
  config.py        TrainConfig dataclass + YAML
  dataset.py       scanning, bucketing, latent/text caching, batching
  atomic.py        files written whole or not at all (a temporary file moved into place)
  lora.py          LoRA injection, ComfyUI-format export/import, sampling-only extra LoRAs
  quant.py         int8 / int8_convrot / nvfp4 weight quantization matching comfy_kitchen, QuantLinear
  sampler.py       flow-matching Euler sampler (reference schedule)
  trainer.py       training loop, saving, sampling, status.json for the UI
  losses.py        the per-element training loss: MSE or band loss (loss_type)
  checkpointing.py selective gradient checkpointing (which blocks keep their activations), checkpointed()
  actoffload.py    activation offloading: checkpointed blocks' saved inputs in pinned RAM (experimental)
  ema.py           weight average (EMA) of the LoRA for saves, samples and probes
  posthoc_ema.py   post-hoc EMA: a moving average of a finished run's checkpoints (scripts/posthoc_ema.py)
  compiling.py     torch.compile settings, the compile_model auto rule, compile stats, the compile cache file
  profiling.py     one-step GPU profile by kernel group (RULZ_PROFILE_STEP), peak RAM, memory snapshots
  race.py          configuration race: settings, round schedule, swapping configurations' LoRAs
  race_parallel.py one configuration per GPU at the same time
  promptcheck.py   probe prompt presets, and the prompt check: a probe render's frame against its prompt's
  likeness.py      likeness probes, the normalized scale and the controller; facesim.py, bodysim.py, bodyshape.py,
                   bodyanchor.py, adaface.py, facenet.py the face and body scorers
  clips.py         video clips: training clips' frames, clip samples and probes as animated WebP
  blockswap.py     block swap; multigpu.py data parallel and model split
  isolation.py     LoRA Isolation; finetune.py / extract_finetune.py full fine-tune and LoRA extraction
  comfy_files.py   the single files per model; downloads.py Hugging Face downloads with progress
  runplan.py       checks before a run starts, and the memory estimate; measured.py measured memory of finished runs
  regions.py       face boxes and person masks; regionsweep.py, regionwatch.py, trainmaps.py region sweeps, watch, maps
  reward.py        reward steps; selftrain.py likeness-filtered self-training
  soup.py          seed soup
  remoterender.py  render a vast.ai run's samples on your PC, with renderhelper.py and renderpool.py
  scorecli.py      likeness scoring for other apps; score_folders.py scores folders of finished samples
  runreport.py     run report (summary picture and PDF); history.py run history for Previous Runs
  train_queue.py   the WebUI's training queue; oom_recovery.py out-of-memory restarts
  checkrun.py      check run: short real-model runs of the untested features, and their pass / fail table
  optimizers/      Automagic 3 and 5, Keel, Hull, Muon / NorMuon, CAME, Prodigy + Schedule-Free
  app/             the new web UI's server side: JSON API, checks, settings_schema.json, the wizard (guide.py)
  train.py         CLI entry point
  moss/model.py    MOSS-Image DiT (vendored, Apache-2.0, OpenMOSS)
  moss/loading.py  download + load (HF layout or single files), quant dispatch, encode helpers
  moss/single_file.py  ComfyUI single-file loaders (dequant, unfuse qkv, text-only Qwen3.5)
  archs.py         the model families behind one interface
  capabilities.py  what each model cannot use; the WebUI and the start check read it
  fibo/            Bria FIBO 2.0: DiT port, loading, VGL prompts, sampler
  krea2/           Krea 2: DiT port, loading (Qwen-Image VAE, Qwen3-VL layer stack), sampler
  qwen21/ flux3/ flux2/ ideogram4/   Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B and 4B, Ideogram 4 and 4.6
  zimage/ anima/ mgit/ sdxl/         Z-Image, Anima, Ostris MGIT, SDXL
  h3/ ph3/ h3image/                  MiniMax H3, P-H3-Image, MiniMax-H3-Image
  pan2/            PAN 2: the video model (stills as one-frame videos, and clips), loading (Wan 2.2 VAE,
                   Qwen3.5-9B), sampler
  wan22/ ltx2/     Wan 2.2 (TI2V-5B and A14B), LTX-2.3 and LTX-2.5
webui.py           the server and the classic NiceGUI UI (runs training as a subprocess)
web/               the new web UI (React source and its build)
configs/           example configs
tests/             smoke tests (no weights needed): python -m pytest tests
                   (CI runs them on the CPU with the versions in tests/requirements-ci.txt)
install.bat / run_webui.bat   Windows install and start;  install.sh / run_webui.sh   the same for Linux;
                   run_webui_tailscale.bat starts it with Tailscale
scripts/vast/      vast.ai: provision.sh (PROVISIONING_SCRIPT), supervisor wrapper + conf, create_template.sh,
                   download_models.sh (the model bucket), rulz_remote.py (reach an instance's runs from your
                   computer) and its instance side rulz_agent.py, rulz_fleet.py (several instances at once),
                   rulz_market.py (find and rent), rulz_send.py (send a run)
scripts/colab/     training a run on Google Colab
scripts/bench.py   short timing runs that wait for idle GPUs (s/step, warm-up, peak memory)
scripts/soup.py, posthoc_ema.py, check_lora.py, hull_agreement.py, torch_index.py   command-line helpers
scripts/pan2/      convert_pan2.py: IFM/PAN2 into single files for ComfyUI and this trainer; verify_pan2.py checks one
comfyui/rulztrainer_likeness/   the ComfyUI likeness scoring nodes
docs/              test results, the Keel and Hull designs, the contracts between the parts, screenshots
Dockerfile         optional vast.ai image with the install baked in
```

</details>

## Adding another model

Model families are `Arch` classes in `rulztrainer/archs.py` (the models listed at the top of this page).

An Arch provides the loading functions (transformer, VAE, text encoder), `encode_prompt` / `pad_embeds`,
`encode_images` / `decode_latents` for its VAE, a sampler, the LoRA module names for the target groups, the export
format, and its reference timestep recipe.

A family with a VAE of its own sets `latent_tag`, so its latents are cached under their own file names.

The transformer must take the trainer's convention, `model(latents, sigma * 1000, embeds, mask)` with the normalized
2x2-patchified latents [B, C, H/16, W/16], and expose `.layers` (the blocks) for block selection, compile and the
model split, plus `split_tail_modules()` (what runs after the last block); `rulztrainer/krea2/` is a clean template,
and `tests/test_krea2.py` checks a port against the diffusers model with tiny random weights.

## License

Open source under the [MIT License](LICENSE). Base models you download (the models, text encoders, VAEs, turbo LoRAs
and training adapters) keep their own licenses; each model's section names its license where it limits use.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).

Credits: the half-size start of MiniMax-H3-Image samples (`sample_speed_boost`) follows SPEED ("Spectral Progressive
Diffusion", Xiao, Chao, Yariv, Wetzstein, 2026) as used by LC Speed Boost (ComfyUI_LC123_nodes, MIT, (c) 2026
lonecatone23) and Fizgig; the code is RulZ's own.
