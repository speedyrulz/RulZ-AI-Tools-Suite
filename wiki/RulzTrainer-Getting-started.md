# Getting started

Install RulZ AI Trainer, train your first LoRA, and pick a model.

## Install

The easy way is the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher: it installs and
updates everything.

**You need:**

- an NVIDIA GPU
- Python 3.10 or newer (the Windows installer asks for 3.10 to 3.12)
- a CUDA build of PyTorch (the installers handle it)

**Without the launcher:**

- **Windows:** download the source from the [latest release](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases),
  double-click `install.bat`, then `run_webui.bat`. It opens the WebUI in your browser.
- **Linux:** `./install.sh`, then `./run_webui.sh [port] [host]`.
- **By hand:** `pip install -r requirements.txt`, then `python webui.py --port 7870` and open http://127.0.0.1:7870.

<details><summary>Versions, another CUDA build, older NVIDIA drivers</summary>

- **By hand**, `requirements.txt` asks for PyTorch 2.9 or newer, diffusers 0.41 or newer and transformers 5.14.1 or
  newer.
- **A different CUDA build on Windows:** pass its PyTorch index URL to `install.bat`, for example
  `install.bat https://download.pytorch.org/whl/cu128`.
- **Older NVIDIA drivers** (v2.46.0): a PyTorch build newer than your driver supports installs without error and then
  sees no GPU. Without an index URL, both installers read the CUDA version your driver supports from `nvidia-smi` and
  install the newest build it runs, with a warning to update the driver when it is older than the default:
  - Windows: cu130, cu128 or cu126
  - Linux: cu128 or cu126

</details>

<details><summary>A Linux machine with no display</summary>

There are no native Browse dialogs: *Browse* opens a browser of that machine's files inside the page instead, and you
can upload your dataset on the Dataset tab.

</details>

<details><summary>No telemetry, and gentler downloads</summary>

- **No telemetry** (v2.45.0): RulZ AI Trainer switches off onnxruntime's and Hugging Face's usage reporting
  (`ORT_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_TELEMETRY=1`) before either library loads. onnxruntime's Linux builds from
  1.29, used for face scoring, otherwise send a device ID and machine details to Microsoft. A value you set yourself
  wins.
- **Downloads** (v2.46.0): Hugging Face's downloader opens up to 64 connections per model file, which can saturate a home
  connection. RulZ AI Trainer caps it at 8 (`HF_XET_FIXED_DOWNLOAD_CONCURRENCY=8`), which still fills a fast link. Set
  the variable yourself for another number.

</details>

## Your first LoRA

Make a dataset of 20 to 60 varied pictures, let the Wizard pick the settings, press **Start** and watch the Monitor.

1. **Make a dataset**: upload your images and give each one a caption.
2. **Open the Wizard** and say what you are training. It fills in the settings.
3. **Pick the model.** It is downloaded on the first run.
4. **Start training** and follow it on the Monitor.
5. **Collect the result**: `output/<job>/<job>.safetensors`.

Since 5.0.0 the app opens in the new UI, where the same work is under **Datasets**, **Train** (its **Guided** view is
the Wizard) and **Runs**. The boxes below name the classic UI's tabs. To follow them word for word, pick **Open the
classic UI** in the gear menu, or open http://127.0.0.1:7870/classic.

<details><summary>1. Make a dataset</summary>

- On the **Dataset** tab click *Create dataset*, name it, open it and upload your images.
- A caption is a `.txt` file with the same name as the image. You can also type captions in the grid.
- 20 to 60 varied images is a normal range for a person.
- Pictures with a transparent background (cut-out PNGs) are trained and scored on white, as a viewer shows them
  (v2.45.0).

</details>

<details><summary>2. Open the Wizard</summary>

Its first page asks what you are training: a **character / person**, a **style** or an **object** (an animal, product
or thing; since v4.19.0).

- **Style and object** runs get their own starting settings and sample prompts but no likeness score, so you pick the
  best checkpoint by eye from the samples, **Test LoRAs** or **Blind compare** on Previous Runs.
- **For a character** it sets up the run in seven pages:
  - Start: name, trigger word and whether the face, the body or both should count (see
    [Character LoRAs](RulzTrainer-Character-LoRAs))
  - Model, Photos, Training, Samples & probes, Extras, and Review & start
- **Starting values:** rank/alpha 32, AdamW 8-bit and a learning rate of 1e-4 (a model can change these where its
  community recipe is known: rank 16 for Anima and Z-Image, for example). The memory, resolution and sample settings
  come from your GPUs and photos.
- **Advanced**, a switch on the first page (the same switch as on the Train tab), shows every setting on each page.
- **Review & start** (also a button at the top) lists any problems first; Start stays off until they are fixed.
- **Extras** asks whether you want experimental settings. *Yes* lists them with a badge for how well each is tested and
  a *What is this?* button that explains it and what testing found. A **race** of several setups is one of them (see
  [Character LoRAs](RulzTrainer-Character-LoRAs#4-race-setups-against-each-other)).
- Anything else, a concept for example, is set up on the Train tab.

![The wizard's first page: what to train, the job name and the trigger word](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/12-wizard-goal.png)

</details>

<details><summary>The same steps in the new UI, by version</summary>

- **4.133.0, a run's page** (press a run on **Runs**) opens on a progress band: a ring with the share done, the step and
  the time left, beside tiles for the likeness, face and body, the loss and the learning rate. The newest pictures and
  the charts are under it, and the other views (Pictures, Charts, Training maps, Log, Files, Settings) are the buttons
  under the run's name.

  ![The new UI's run page since 4.133.0: the progress band with its ring and number tiles above the newest pictures](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/11-new-ui-run-page.png)

- **4.132.0, All settings** (the switch at the top right of Train) shows the eight sections as a strip of tiles, each
  section's groups as tabs, and every setting as a tile with its hint under the control. **Find a setting** at the top
  opens the search.

  ![The new UI's All settings page since 4.132.0: the section strip, the groups as tabs and the setting tiles beside the Your run ticket](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/10-new-ui-all-settings.png)

- **4.131.0, Guided** shows a path of steps across the top (each step with its value now, an amber mark where something
  is missing and a Start flag at the end), a picture for each goal, and a **Your run** ticket on the right with a tick
  for each part of the run, the estimates and Start. In a window narrower than 1,240 px the ticket is a bar at the bottom
  that opens as a sheet.

  ![The new UI's Guided page since 4.131.0: the path of steps, the three goal tiles and the Your run ticket](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/09-new-ui-guided.png)

- **4.130.0, the frame** is a **left rail** in place of the top bar: the five places, a card for the run that is going,
  this machine's GPUs, memory and free disk space, then Search, Help, the theme switch and the settings gear. Text and
  controls are larger throughout. The rail shrinks to icons in a window narrower than 1,240 px.

  ![The new UI since 4.130.0: the left rail with the places, the running card and the machine's meters, beside the Runs list](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/08-new-ui-rail.png)

- **4.102.0** adds:
  - **Help** (the **?** button): the manual as topics, and every setting's full text behind its (i) button
  - **Ctrl+K** search and a short first-run guide
  - **Settings > Keys** for the Hugging Face token, Civitai token and vast.ai key
- **4.94.0**: **Train** has the same Wizard as its **Guided** view, with recipes to start from (character, style, object
  and your own).

</details>

<details><summary>3. Pick the model</summary>

- The default is single safetensors files from Comfy-Org, downloaded on the first run: about 10 to 20 GB depending on the
  model and the quantization, about 32 GB for P-H3-Image, about 50 GB for MiniMax-H3-Image and over 50 GB for MiniMax H3.
- *Download now* fetches them ahead of time.
- PAN 2 has no published single files: make them once with the included converter, or train from its 81 GB Hugging Face
  folder (see [Models and memory](RulzTrainer-Models-and-memory)).
- While a run downloads, the log shows the progress (since 3.19.1).

</details>

<details><summary>4. Start training, and what the Monitor shows</summary>

**Before it starts** it lists the usual mistakes, with **Start anyway** (it never blocks a run). The wizard's review shows
the same list:

- images with no caption
- captions that already contain the trigger word (it is added to every caption, so they would have it twice)
- a learning rate far outside the usual range
- the first warning of a current *Check dataset* report (see
  [Dataset tools](RulzTrainer-Dataset-tools#check-dataset-since-v4180))

**The Monitor tab** shows progress, the loss curve, the gradient norm, sample images and, for a character, the likeness
scores. On a screen 1640 px or wider its status tiles sit in a column on the right and the GPU, disk and memory tiles in
one on the left, and both stay in view while you scroll.

**Two notices above the charts.** One names the settings of this run that are off or have no effect, and why: for
example a body loss without person masks. The other names a save, a probe or a sample round that failed while the
training goes on. It goes away once the same job works again. The log has the details.

**Save now and Sample now** (beside *Stop*) save the LoRA, or render your sample prompts, once after the current step.
The run goes on and trains the same as without them. The files get the usual names, the samples their likeness scores,
and a save counts for the limit on kept checkpoints.

A save writes a training state too when each LoRA save does (the default), so the run can be resumed from there. Both
work while the run trains its steps, on this PC and on vast.ai; *Sample now* needs sample prompts. A full fine-tune
saves at the end of its cycle, and a race saves or samples the configuration that trains now. Tested on a CPU with small
runs, not yet on a GPU.

**You can close the page.** Training runs as its own process, so closing or reloading the page does not stop it. Switching
to another tab and back does not reload the page.

</details>

<details><summary>Line up more runs: the queue</summary>

- **Add to queue** lines the run up to start by itself once the current one (and any queued before it) is done.
- The Monitor's *Queue* section reorders, removes, pauses and resumes waiting runs.
- *Kill* pauses the queue, *Stop* moves on to the next run.
- Each queued run keeps a copy of the settings it was added with, so you can set up the next one right away.
- Keep the WebUI running: it is what starts the next run (a WebUI restarted with runs waiting pauses the queue until you
  resume it).
- If the queue's file (`output/_queue.json`) is damaged, a notice says so and a new queue starts. The runs that waited
  are kept beside it in `_queue.unreadable-<time>.json`. Add them again, then move or delete that file.

</details>

<details><summary>One name, one run: what happens to a name that is taken</summary>

A new run never goes into a folder that already holds an earlier run's files (a LoRA, a training state, or sample and
probe pictures from after step 0). Two runs in one folder would mix their files, and the later one would write over files
of the same step.

- Since v4.140.0 *Start training* and *Add to queue* do not refuse such a job name any more (they did from v3.20.0): the
  run is numbered, `my_lora_001`, `my_lora_002` and so on, and the message after the click says so.
- The name on the page stays as you typed it, and the review warns before the click ("This run will be named
  'my_lora_001' ...").
- A run you stopped in its first minutes to fix a setting leaves the name free.
- To train a run further, use *Resume from training state* with one of its own `state_...` folders: that is the same run,
  it starts as before and keeps its name.
- A seed soup, a probe noise check and a run that starts from a LoRA file are runs of their own and are numbered too.

</details>

<details><summary>Notifications and after-queue actions (v4.15.0)</summary>

Both are only offered on a page opened on the PC the WebUI runs on, not over Tailscale or the network.

- **Notifications** in the *Queue* section sends a message to ntfy, a Discord webhook or a webhook of your own when a run
  finishes, fails or is stopped, when the queue is empty, or when a vast.ai run needs you (lost, failed, a watch went
  off).
  - It also tells you when the queue paused because a run could not start, and when a rented instance could not stop
    itself after its runs. A channel you saved before these two existed keeps its own list: tick them there.
  - Job names, steps and instance numbers are sent, and nothing is sent until you add a channel.
  - **Send a test** checks it.
  - Each channel can also tick **Send pictures** (a small copy, without metadata, of the best probe or else the newest
    sample) and **Link to the run** (opens the run over Tailscale; start the WebUI with `--tailscale`). Both are off and
    apply to the finished, failed and stopped messages.
  - A picture leaves your PC: anyone who knows a public ntfy topic can see it, ntfy.sh keeps it for a few hours and
    Discord keeps it. If a picture cannot be sent, the text still arrives.
  - The URLs are kept in `.rulz_settings.json` in the app folder: keep them to yourself.
- **When the queue is empty** can put the PC to sleep, hibernate it, shut it down or run a command of yours, once, after a
  60 s countdown you can cancel. When the countdown ends it looks again and does nothing while a run, a queued run, a LoRA
  test or a vast.ai run is still going.
  - A download from vast.ai is waited for instead: a new countdown starts when it has finished.
- **Test the LoRAs when a run ends** (off by default; the *Queue* section, or *Settings* > *This PC* in the new UI) tests
  the best, final and 2 newest saves of every finished run on this PC before the next queued run starts, and sends you
  the winner. Sleep or shutdown waits for it. See *Automatic test when a run ends* under
  [Test LoRAs](RulzTrainer-Previous-runs#test-loras). Not yet tried on a real GPU.

</details>

<details><summary>Keep this PC awake, and a warning when a GPU is in use (since 5.3.0 and 5.6.0)</summary>

Both are in the *Queue* section, or under *Settings* > *This PC* in the new UI, and on by default.

- **Keep this PC awake while it works** (Windows only) stops Windows from going to sleep by itself during a training
  run, a queue that is not paused (this PC's or the Fleet's), a LoRA test or scoring, vast.ai runs, sends and downloads,
  the countdown above, and while **Render on this PC** is switched on for an instance (also between its rounds).
  - The screen can still turn off, and the sleep button and the lid work as before.
  - A training run also keeps the PC awake by itself, so it is covered when the WebUI is closed, even if you switch the
    setting off while it runs.
  - Not yet tried on a real Windows PC.
- **Warn when a GPU is already in use** (from 2.5 GB) warns when other programs, such as ComfyUI or a game, already hold
  that much memory of a GPU the run uses. The run still starts. 0 turns it off.
  - It names the GPU and how much is taken: in the new UI's summary, on the wizard's last step, in the classic *Before
    you start* dialog, and in the start message and `train.log`, also for queued runs. The program is not named.
  - A send to vast.ai never shows it. GPUs the app is using itself are left out, also for half a minute after that work
    ends, so a queued run that starts right after another is not checked on the same GPU.
  - Not yet tried on a real GPU.

</details>

<details><summary>5. Collect the result</summary>

- `output/<job>/<job>.safetensors` is the final LoRA.
- `output/<job>/<job>_<step>.safetensors` are the checkpoints saved along the way.
- The Monitor's *Log & files* view (*Saved files*) downloads any of them (pick one in the dropdown), all of them as one
  zip, the run's logs and settings as a zip, or every probe or sample image as a zip.
- To use the LoRA, see [ComfyUI](RulzTrainer-ComfyUI).
- Switch on *Run report when training ends* (Train tab, *Saving & samples*) for a summary picture and a PDF of the run
  ([Run report](RulzTrainer-Training-options#run-report)).

</details>

<details><summary>The Train tab, saved settings and the command line</summary>

The **Train** tab holds every option, one section at a time: pick it in the list on the left (Job, Model, Dataset, LoRA
and so on).

- Each setting's explanation sits beside it, and rarely changed ones are folded under *Advanced*.
- *Save* and *Load* (in the *Job* section) keep the whole form as a YAML file in `configs/`. *Download* and *Upload* beside
  them do the same with a file on the device your browser runs on, for when the WebUI runs on another computer.
- The page keeps every setting and the *Advanced* switch as you change them, so a reload or a restart comes back as you
  left it, and *Reset* puts the defaults back.

The same settings run from the command line:

```bash
python -m rulztrainer.train --config configs/example.yaml --set steps=1000 --set job_name=my_lora
```

</details>

## Which model?

A table of every model the trainer supports, its size and what to train and use it on.

<details><summary>Show the table</summary>

| Model | Size | Notes |
|---|---|---|
| **Krea 2** | 12B | Train on **Raw**, use the LoRA on **Turbo** (or Raw). |
| **MOSS-Image** | 5B | Base or SFT checkpoints. |
| **FIBO 2.0** (Bria) | 8B | Train on **dev**, use the LoRA on **Edit Turbo** in diffusers (ComfyUI does not load RulZ AI Trainer's FIBO LoRAs). |
| **Qwen-Image 2.1** | 7B | Text-to-image LoRAs on one 16 GB card, with Fizgig's training adapter (on by default). Use the LoRA on the base model or Turbo. |
| **FLUX 3 Klein** (Black Forest Labs) | 5.5B | Train on **Base**, use the LoRA on Base or the 16-step distilled Klein. One 16 GB card trains it in bf16. Accept the FLUX Kommunity License on Hugging Face once first. |
| **FLUX.2 Klein 9B** (Black Forest Labs) | 9B | Train on **Base**, use the LoRA on Base or the 4-step distilled Klein. Text-to-image only. Non-commercial license: accept it on Hugging Face once first. Not yet tried in a real training run. |
| **Ideogram 4** | 9.3B | One 16 GB card (int8). Trained on structured JSON captions (more under the table). Non-commercial license, which covers your LoRA too. |
| **Ideogram 4.6** | 9.3B | One 16 GB card (int8). The Ideogram 4 backbone; it reads plain captions as written. Text-to-image only, with Fizgig's training adapter (on by default). Gated, non-commercial license: accept it on Hugging Face once first. |
| **MiniMax H3** | 33B | Experimental. A video + audio model: your pictures train as one-frame videos, and video clips as clips (since 3.13.0), for use in H3 video generation. Since 4.121.0 clips with sound and plain recordings can teach it a voice (not yet run on the real model). Needs two 16 GB cards (model split) or one with block swap and plenty of RAM. Users in the USA, EU, UK and South Korea must apply for MiniMax's license. |
| **P-H3-Image** (PrunaAI) | 33B | Experimental. PrunaAI's image version of MiniMax H3: 8 steps, no guidance. Text-to-image LoRAs with ostris' training adapter (on by default). Same memory as MiniMax H3, and the same license terms. Not yet tried in a real training run. |
| **MiniMax-H3-Image** (MiniMax) | 33B | Experimental. MiniMax's own image model: 6 steps, no guidance, made for 4 to 20 megapixel pictures. Text-to-image LoRAs, trained with Fizgig's MiniMax-H3-Image training adapter by default. Same memory as MiniMax H3, and it uses H3's text encoder files. Its own license excludes the USA, EU, UK and South Korea unless MiniMax authorizes the use. Run on the real model since 3.11.0 (one RTX 5090, int8). |
| **PAN 2** (IFM) | 29B | Experimental. A video model: your pictures train as one-frame videos, and video clips as clips (since 3.13.0), for use in PAN 2 video generation. Run on the real model in NVFP4: fits a 24 GB card whole, or a 16 GB card with block swap. It reads structured JSON captions only; a plain caption is wrapped into that structure automatically. An 81 GB download (or single files you make with the included converter). The LoRA needs a ComfyUI build with PAN 2 support. |
| **FLUX.2 Klein 4B** (Black Forest Labs) | 4B | The 9B's little sibling (Apache 2.0, not gated): 7.75 GB in bf16, with the Qwen3-4B text encoder. |
| **Z-Image** (Tongyi-MAI) | 6.15B | Base and the 8-step Turbo (Apache 2.0, not gated), LoRAs and full fine-tunes, with a training adapter for Turbo. 12 GB cards with block swap. |
| **Anima** (CircleStone Labs) | 2B | An anime and illustration model (not gated). Train on **Base**, previews render on **Anima Turbo** (10 steps, no guidance). Also the community's 40-block **Anima 2.9B**. LoRAs from 8 GB cards, saved in kohya's format for ComfyUI. Non-commercial license, which covers your LoRA too. LoRA only: no full fine-tune, LoKr, OFT or DoRA. Not yet run on the real model. |
| **Ostris MGIT** (Ostris) | 7B | Experimental. A preview whose weights will change (Apache 2.0, not gated), and not a diffusion model: it fills in hidden picture codes. Plain LoRAs from pictures and captions; 16 GB cards in int8, 12 GB in nvfp4. Tried on the real model and in ComfyUI. |
| **SDXL** (Stability AI) | 2.6B | Experimental. Also its fine-tunes (Illustrious, Pony, NoobAI…), from a Hugging Face folder or one all-in-one checkpoint; saved in kohya's format for ComfyUI. Not yet run on the real model. |
| **Wan 2.2 TI2V-5B** (Wan-AI) | 5B | Experimental. Text-to-video LoRAs from pictures and clips (Apache 2.0, not gated). Not yet run on the real model or in ComfyUI. |
| **Wan 2.2 T2V-A14B / I2V-A14B** (Wan-AI) | 2 × 14B | Experimental. Text-to-video and image-to-video LoRAs: two experts trained in one run, saved as a high-noise and low-noise LoRA pair. Not yet run on the real models or in ComfyUI. |
| **LTX-2.3** and **LTX-2.5** (Lightricks) | 22B | Experimental. Text-to-video LoRAs with sound, from pictures and clips (LTX-2.5 is gated). Not yet run on the real models or in ComfyUI. |

![The wizard's model page: a card per model](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/03-wizard-model.png)

**Ideogram 4 and captions:**

- A same-name `.json` caption wins over the `.txt`, and a plain caption is wrapped into JSON.
- For one character, community trainers report plain captions doing as well or better; JSON with correct boxes is what
  several characters need.
- Since 3.56.0 the wizard picks the community's character setup (LoKr factor 4, Automagic 3 at 1e-5, previews without the
  turbo LoRA).
- Other trainers' users report that with short plain captions it starts by predicting its built-in refusal image (a very
  high loss for a few hundred steps, then it learns). Since 3.36.0 the run warns when most captions are short plain text.
  Richer or `.json` captions avoid it.

</details>

<details><summary>How many steps the previews take, per model</summary>

Each model has its own sample defaults. Since 5.32.0 a new setup uses the *Fizgig* preview recipe (`preview_recipe`). A
setup saved before that keeps the *Classic* one. Likeness scores made under different recipes are not comparable.

These models differ between the two (CFG 1 unless noted):

| Model | New setup (Fizgig) | Saved before 5.32.0 (Classic) |
|---|---|---|
| MOSS-Image | 8, CFG 2, turbo LoRA at strength 0.6 | 12, turbo LoRA |
| Krea 2 | 10, turbo LoRA at strength 0.7 | 8, turbo LoRA |
| MiniMax H3 | 6, another turbo LoRA at strength 0.75 | 8, turbo LoRA |
| SDXL | 30, CFG 3, no turbo LoRA | 8, the DMD2 LoRA and an LCM sampler |
| FLUX 3 Klein | 16, the distilled Klein as the sampling model | 50, CFG 3.5, on Base |
| Z-Image Base | 8, Z-Image Turbo as the sampling model | 30, CFG 4, on Base |

These are the same under both:

| Model | Preview steps | Made with |
|---|---|---|
| Qwen-Image 2.1, LTX-2.3, LTX-2.5 | 8 | their turbo or distilled LoRA |
| FIBO 2.0 | 4 | its turbo LoRA |
| Wan 2.2 T2V-A14B / I2V-A14B | 4 | the Lightning LoRA pair |
| Ideogram 4 | 20, CFG 7 | no turbo LoRA: picking the model turns it off. With it on: 8 |
| Ideogram 4.6 | 12 | no turbo LoRA needed |
| P-H3-Image | 8 | no turbo LoRA needed |
| MiniMax-H3-Image | 6 | no turbo LoRA needed |
| Anima | 10 | Anima Turbo as the sampling model. Without it: 20 at CFG 4.5 |
| FLUX.2 Klein 9B | 4 | the distilled Klein, set as the sampling model since 5.2.0. Clear it to preview on Base at 40 steps, CFG 4.5 |
| FLUX.2 Klein 4B | 50, CFG 4 | no turbo LoRA |
| Z-Image Turbo | 8 | no turbo LoRA |
| Ostris MGIT | 30, CFG 3.5 | no turbo LoRA |
| Wan 2.2 TI2V-5B | 40, CFG 5 | no turbo LoRA |
| PAN 2 | 50, CFG 2.5 | no turbo LoRA. Single frames, about 20 to 30 seconds each on an RTX 5090, or short video clips when you set *Frames per sample* above 1 |

Sample size is an aspect ratio plus a resolution in megapixels.

</details>

## Look and feel

The WebUI has a dark and a light look. The first time you open it in a browser it asks which one you want. The sun / moon
button switches at any time: beside Help in the new UI, at the top right in the classic UI.

To end a run, **Stop and save** (*Stop* in the classic UI) saves the LoRA first, and *Kill* ends it at once without a save.

![Choose your look, on the first visit to the classic UI](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/05-choose-your-look.png)

Next: [Models and memory](RulzTrainer-Models-and-memory) if the card is small, or [Character LoRAs](RulzTrainer-Character-LoRAs) if you are
training a person.
