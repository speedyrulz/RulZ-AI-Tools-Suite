# RulZ AI Trainer

RulZ AI Trainer teaches an image or video model a new person, style or thing from your own pictures (a LoRA). It
runs in your browser: a wizard picks the settings from your GPU and your pictures, and while it trains it checks how
much each save looks like your subject and keeps the best one. The finished files load in ComfyUI.

<details><summary>Which models it trains</summary>

- **Image models:** Krea 2, MOSS-Image, Bria FIBO 2.0, Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B, FLUX.2 Klein
  4B, Z-Image, Anima (and its community 2.9B version), Ideogram 4, Ideogram 4.6, P-H3-Image, MiniMax-H3-Image, Ostris MGIT and SDXL (with its
  fine-tunes such as Illustrious, Pony and NoobAI).
- **Video models:** MiniMax H3, PAN 2, Wan 2.2 TI2V-5B, Wan 2.2 T2V-A14B, Wan 2.2 I2V-A14B, LTX-2.3 and LTX-2.5. They
  train on pictures and on video clips; LTX-2.3, LTX-2.5 and (experimental) MiniMax H3 learn sound as well.
- **Experimental:** the H3 models (MiniMax H3, P-H3-Image, MiniMax-H3-Image), Ostris MGIT, PAN 2, the Wan 2.2 models,
  LTX-2.3, LTX-2.5 and SDXL. Several of these have not been through a full real training run yet; the
  [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#readme) says which.
- **Where the files load:** ComfyUI, with two exceptions: FIBO 2.0 LoRAs load in diffusers, and PAN 2 needs a
  ComfyUI build with PAN 2 support (see [ComfyUI](RulzTrainer-ComfyUI)).

Model details, download sizes and how much graphics memory each needs are in
[Models and memory](RulzTrainer-Models-and-memory).

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/09-new-ui-guided.png" width="46%">
  <img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/11-new-ui-run-page.png" width="46%">
</p>

## Start here

| I want to... | Go to |
|---|---|
| Install it and train my first LoRA | [Getting started](RulzTrainer-Getting-started) |
| Fit a model on a 12-16 GB card, or use two GPUs | [Models and memory](RulzTrainer-Models-and-memory) |
| Train a person and measure how well it looks like them | [Character LoRAs](RulzTrainer-Character-LoRAs) |
| Compare my past runs' likeness scores side by side | [Previous runs](RulzTrainer-Previous-runs) |
| Find which finished LoRA, at which strength, looks most like my subject | [Test LoRAs](RulzTrainer-Previous-runs#test-loras) |
| Clean up a dataset, or keep my subject off other people | [Dataset tools](RulzTrainer-Dataset-tools) |
| Compare settings, schedules, fine-tune, keep fewer saves | [Training options](RulzTrainer-Training-options) |
| Use the LoRA, or score images, in ComfyUI | [ComfyUI](RulzTrainer-ComfyUI) |
| Rent a vast.ai GPU and send a run there from the trainer | [Rent a GPU and send a run there](RulzTrainer-Cloud-and-remote#rent-a-gpu-and-send-a-run-there-450) |
| Train on a rented GPU or from my phone | [Cloud and remote](RulzTrainer-Cloud-and-remote) |
| Fix an error | [Troubleshooting](RulzTrainer-Troubleshooting) |

## What it can do

- **About twenty image and video models** (listed above), mostly from ComfyUI's single safetensors files (int8 by
  default where one is published, downloaded on the first run; for PAN 2 you make them once with the included
  converter), with each model's turbo or distilled LoRA (where one exists) for fast sample previews.
- **Video clips**: the video models also train on clips and render clip samples and probes; LTX-2.3 and LTX-2.5
  train sound too.
- **LoRA, LoKr, OFT and DoRA** adapters, or a **full fine-tune** that is then extracted into a LoRA. The newer opt-in
  kinds are in [Training options](RulzTrainer-Training-options#adapter):
  - BOFT, LoHa, GLoRA, DeLoRA, PSOFT and HRA
  - the combined kinds OFT + LoRA, OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr
  - an EVA start for LoRA, and the NoRA starts (`lora_init: nora_init` and `nora`)
- **Self-tuning optimizers**: Automagic 3 and 5 (ported from ai-toolkit) and Keel (Automagic 5 or 3 tuned for
  character LoRAs) find the learning rate themselves.
- **Likeness probes**: every few steps it renders a headshot and a full-body image and scores them against your
  reference photos, keeps the best checkpoint, can stop early and can steer the learning rate.
- **Run history**: every run's likeness scores are kept, and any number of runs can be overlaid on the Previous Runs
  tab to compare them. A **run report** (a summary picture and a PDF) sums up a finished run.
- **Configuration races**: train several setups in one run and let the probes pick the winner, one contender per GPU
  if you have two, or run them as a relay where every racer continues from each round's winner (the best of
  several seeds at every probe).
- **LoRA Isolation**: keeps your character's look off everyone else in a picture.
- **A dataset page** to upload, caption, find face and body outliers and near-identical photos and move them out
  without deleting anything, or to pull a password-protected zip or .7z dataset from Hugging Face
  ([Dataset tools](RulzTrainer-Dataset-tools)).
- **Small cards**: int8 / nvfp4 weights, block swap, selective checkpointing, two-GPU data parallel or model split.
- **Remote**: Google Colab, a vast.ai template, the **GPUs** page (the **Fleet** tab in the classic UI) that runs
  several vast.ai instances from your own computer, and Tailscale access from your phone.

The full reference, with every option and the measurements behind the defaults, is the
[README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/README.md#readme). New releases are on the
[Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page.

## Recent versions

The newest versions in short. The boxes under the table hold the details and every older version.

| Version | What changed |
| --- | --- |
| 5.39.0 | LoRA Isolation no longer writes "an man" when captions say "an old man". SAM 3 loads once it is downloaded, also with an expired or missing Hugging Face login; before, person masks and body scores quietly fell back to MediaPipe. ComfyUI's 4-bit (`w4a8`) text encoder files load for MiniMax H3 and MOSS-Image: a smaller download, the same memory as int8 (a few layers of the real H3 file were checked; no training run yet). Body scoring works when the trainer's folder has accented or Chinese letters. SDXL v-prediction models with zero terminal SNR preview with Euler. Saved LoRAs name their base model where LoRA managers look. |
| 5.38.2 | Fixes from a full check of the app: rentals stop more reliably, resumed runs keep the right best LoRA, damaged files are reported, and menus and dialogs fit low windows and phones. |
| 5.38.1 | Nothing new to see: a script for testing SaladCloud on real machines. |
| 5.38.0 | Nothing new to see: a run on SaladCloud can now go on when its machine is taken away. SaladCloud still cannot be chosen. |
| 5.37.4 | Long run names fit on a phone and in dialogs. Otherwise more groundwork for SaladCloud. |
| 5.37.3 | A message about a send to vast.ai that needs you now says what is wrong. Otherwise more groundwork for SaladCloud. |
| 5.37.2 | Nothing new to see: the next piece of groundwork for SaladCloud as a second cloud. |

<details>
<summary>Versions 4.170.0 to 5.37.1</summary>

| Version | What changed |
| --- | --- |
| 5.37.1 | Nothing new to see: groundwork for SaladCloud as a second cloud. |
| 5.37.0 | **When the queue pauses because a run could not start, the app says why.** Runs, the run's own page, GPUs and the Fleet queue show the reason. |
| 5.36.3 | The classic UI: headings and labels are in normal letters instead of capitals. |
| 5.36.2 | A rented machine's GPU stays listed when its driver leaves out a reading such as the temperature. The SaladCloud image passed its first test on a real machine. |
| 5.36.1 | Three fixes to the screens: the disk bar on GPUs shows how full the disk is, the filters of Rent work with the keyboard on a phone, and Runs shows Best likeness in full on a tablet. |
| 5.36.0 | Nothing changes in the app. For developers: an image of the Trainer for SaladCloud, and a way to reach a machine there. Training on SaladCloud cannot be chosen yet. |
| 5.35.2 | The classic UI: after you answer a question with the keyboard, the focus is back on the button that asked it instead of at the top of the page. |
| 5.35.1 | Fixes to the screens: removing a waiting run asks first, the keyboard keeps its place when a page changes, and colours that said the wrong thing. |
| 5.35.0 | **Workflows: a rented machine that is far too slow is replaced.** A training no longer uses up its paid hours on the download of the model. |
| 5.34.0 | NoRA: two new ways to start and train a LoRA, off by default. They need a much lower learning rate. |
| 5.33.1 | The ComfyUI likeness node keeps its body model on the GPU for a whole batch instead of moving it for each picture. |
| 5.33.0 | **Workflows and vast.ai: you see what a rented machine downloads.** Before its first step a run on a rented machine shows what it does, such as the model file it downloads and how far that is, instead of "step 0 of ?". When you stop a workflow's training, the LoRA files it saved are copied into the folder of that step, under `saved-so-far`. |
| 5.32.4 | **Speed fixes from an audit, for vast.ai.** Saving samples to Google Drive at the end of a run is quicker, so a finished rental bills for less time: small files go together, 320 pictures with 7 calls to the rental instead of 320. As before, a rental is only destroyed when Google shows every file. Sending a model uses one connection instead of a new one every 64 MB, goes on where it was after a drop, and **Cancel** works at once. Watching a rental uses about a third of the upload. (Counted with a simulated rental.) |
| 5.32.3 | **Speed fixes from an audit.** Picture grids (Pictures, Compare, LoRA test results) load small copies, and the viewer still shows the original: 3 MB instead of 57 MB for the first screen of a run with 1024 px samples, and nothing is downloaded again when you come back (runs on a rental and the newest pictures on Overview still load in full size). Paging through a dataset of 5,000 edit pairs takes 50 ms instead of about 0.6 s of processor time, and the Compare slider moves smoothly. Likeness checks look at each picture once: in a run with 3 people a probe needs half the face and pose detections, with the same scores. Samples are saved faster (their PNG files are larger, about 10 to 15% in a test with made-up pictures, and every pixel is the same), and fast training steps write the status file at most twice a second. A training state on a vast.ai rental is downloaded once instead of again and again, and vast.ai is not asked all the time when nothing is running there. Of the classic pages you left or closed, only the last three are kept in memory. (Times measured on a Linux server's processor, the rental parts in a simulation.) |
| 5.32.2 | **Speed fixes from an audit.** The page opens about twice as fast: it no longer waits for PyTorch, which loads while you can already look around. The Train page finds out faster which settings do not go together. Pages, caption search and the caption check of a dataset with thousands of pictures, the list of previous runs, the run report, the Clarity score and the grid of a LoRA test are faster too. Quitting in the first seconds ends cleanly. |
| 5.32.1 | **Fixes from an audit of the screens.** In the new UI, questions that remove, stop or replace something open on their safe button, so Enter no longer does it by accident. **Stop the instance now** asks first. Enter saves the password, a click on a tick box's text ticks it, icon buttons say what they do when you point at them, and the keyboard stays in place after a menu or a question. In **Start it** for a stopped instance, Enter now starts it. |
| 5.32.0 | **Samples and probes render as Fizgig's previews do** in new setups. Saved setups and resumed runs keep theirs. |
| 5.31.1 | **Test LoRAs uses the turbo LoRA again** when the run left it on auto. Repeat older tests of such runs: their pictures were made without it. |
| 5.31.0 | New Ideogram 4 setups use the **Guidance LoRA** for previews. Saved configurations keep their own choice. |
| 5.30.0 | **Guidance LoRA** for Ideogram 4 previews (off by default): it brings the pass without the prompt closer to Ideogram's second model. |
| 5.29.2 | Fixes from an audit: rented machines that kept billing after a Stop, one failed save that ended a whole run or race, and faster uploads. |
| 5.29.1 | Two fixes: test images with a LoRA from Google Drive work, and a run whose Training GPU was left empty starts instead of ending at once. |
| 5.29.0 | **Repeat races that ran side by side** on several GPUs with an older version: their results are not reliable. Also new: *Save now* and *Sample now*, your own noise levels for sample pictures, and leaving out pictures that cannot be read. Many fixes. |
| 5.28.0 | A rented machine can download datasets, LoRAs and saved caches from your Google Drive. |
| 5.27.1 | The app starts faster on Windows: its tray icon no longer waits about 2.5 seconds before starting the server. |
| 5.27.0 | Fleet downloads can go straight from a rented machine to Google Drive, to this PC, or to both. |
| 5.26.3 | An unexpected error can no longer keep the Trainer from following the stops of rented machines, and groundwork for a second cloud. |
| 5.26.2 | No change in the app: a trial showed that SaladCloud can end a run by itself at a set time. |
| 5.26.1 | No change in the app: the developers' SaladCloud trial script and plan. |
| 5.26.0 | A workflow can train and test on a rented vast.ai machine. |
| 5.25.0 | An outbid rental is no longer taken for a stopped one, and groundwork for workflows on rented machines. |
| 5.24.5 | Smaller latents on high-noise steps work with Keel and region sweeps, and the log says why a batch stayed at full size. |
| 5.24.4 | The SaladCloud trial script's exit and disk tests run in a real shell. |
| 5.24.3 | The SaladCloud trial script no longer ends over the form of a host key's fingerprint. |
| 5.24.2 | The SaladCloud trial script works with SaladCloud's rules for names and start commands. |
| 5.24.1 | A finished workflow step no longer shows its copying one short. |
| 5.24.0 | Held-out identity has its own tile on a run's page. |
| 5.23.0 | RulZ AI Trainer can now test your LoRAs by itself when a run ends. |
| 5.22.0 | Paint over parts of a photo that training should ignore. |
| 5.21.0 | **Signal correction noise (experimental, off by default).** New `signal_correction_noise` setting, from AI-Toolkit: a little of the inverted picture is mixed into the training noise, fading to none at pure noise, so the model learns to push harder toward the picture. Try 0.1; too high can oversaturate. It can be raced. Every model except Ostris MGIT. Not yet tried in a real training run here. See [Loss type](RulzTrainer-Training-options#loss-type-loss_type). |
| 5.20.0 | Caption embedding noise (Conditional Embedding Perturbation). |
| 5.16.0 | Copy to ComfyUI now writes an info card. |
| 5.15.0 | Notifications can now carry a picture and a link. |
| 5.13.1 | Nothing changes in the app. Adds a plan and a developer script for trying SaladCloud; training there is not available yet. |
| 5.13.0 | Security and stability fixes from an audit. |
| 5.7.0 | Test your LoRA together with others. |
| 5.6.0 | You are warned when a GPU is already in use. |
| 5.5.0 | Test LoRAs now suggests a file and strength. |
| 5.4.0 | Clean up a dataset without leaving the page. |
| 5.3.0 | Your PC stays awake while the Trainer works. |
| 5.2.3 | A rented instance no longer stops in the middle of a LoRA test. |
| 5.2.2 | Less graphics memory and RAM at the peaks, with the same results. |
| 5.2.1 | Google Colab: a tampered run package can no longer delete other folders. |
| 5.2.0 | FLUX.2 Klein 9B samples as Fizgig does. |
| 5.1.0 | Train on Google Colab. |
| 5.0.0 | The new UI is what opens now. |
| 4.170.6 | Faster CAME, Prodigy + Schedule-Free and LoRA averages. |
| 4.170.5 | Faster start, lists and pages, from a speed audit. |
| 4.170.4 | RulZ AI Trainer Optimizer shows a saved dataset check about two seconds sooner. |
| 4.170.3 | FLUX.2 Klein 9B previews work again. |
| 4.170.2 | Less repeated work, and PyTorch 2.16. |
| 4.170.1 | A changed learning rate takes effect on resume; Hull fixes, and a step-size race. |
| 4.170.0 | Automagic 5 catches up with ai-toolkit. |

</details>

<details><summary>Details of 5.x and 4.170</summary>

- **5.39.0: Isolation captions, SAM 3 without a login, and 4-bit text encoders.** LoRA Isolation reads "an old man" as
  "a man" and no longer writes "an man". A downloaded SAM 3 loads from its own folder, and an interrupted download is
  completed. MiniMax H3 and MOSS-Image read ComfyUI's `w4a8` text encoder files. No training run or real MOSS `w4a8`
  file has been tried yet.
- **5.38.2: Fixes from a full check of the app.** Each fix has a test. The main ones were also tried on rented GPUs: both automatic stops (one with a full disk), sending files, destroying, MiniMax H3 fp8, LTX-2.3 fp8 and FLUX.2 Klein 4B. A stop that vast.ai refuses or ignores was only simulated.
  - **Rentals:** a machine with a full disk still stops itself when idle. A stop that fails, or that vast.ai accepts but does not carry out, is asked again, and you are told. A machine counts as destroyed only when vast.ai's whole list no longer has it. Sending many files works with Git for Windows' ssh.
  - **Training:** saving the best LoRA no longer cancels a checkpoint that was still waiting. Automagic and keel keep their lowest learning rate. Region sweep and region watch go back to the right step when a run is resumed from an older one. A LoRA that matches nothing in the model is refused instead of ignored. An LTX-2.3 run with a wrong model path stops with a message; before, it trained on the downloaded dev model. Scaled fp8 files of MiniMax H3 load.
  - **Problems are shown:** a setting that could not be used, a side job that failed, a damaged queue file and a damaged zip list now say so.
  - **Pages:** the Config and instance menus, the Send dialog and Your run fit low windows. Number boxes take 0,0002 and say why a value is refused. Stop and save asks first. The rent button names the price. Pictures without a caption are listed under Check. When the trainer is off, the pages say that.
  - **Notifications:** two new events, the queue paused and the instance could not stop itself. Channels you made earlier have to tick them.
  - **Speed:** a caption search in a dataset of 4,000 pictures takes 0.11 s instead of 0.28 s (CPU only, Intel Xeon at 2.1 GHz).
- **5.38.1: A test for SaladCloud on real machines.** Nothing in the app changes. A script orders two machines, takes one of them away
  in the middle of a run, and looks whether the run goes on and whether SaladCloud ends the other one by itself. It costs money and is
  not needed for using the app: SaladCloud can be chosen once this test has passed.
- **5.38.0: A run on SaladCloud goes on when its machine is taken away.** Nothing new shows in the app yet, and
  SaladCloud cannot be chosen. SaladCloud's machines are the PCs of other people, and one can go at any moment.

  The app then waits for the next machine (nothing is billed while none runs), sends the models and files there again,
  and goes on from the newest training state on this PC, within the same spending limit. A race and a full fine-tune
  begin from the start, once at most.

  This PC and the app have to be on for it. Tested against a pretend SaladCloud only: nothing was rented for it.
  SaladCloud can be chosen after a test on a real machine.
- **5.37.4: The screens for SaladCloud, still switched off.** Nothing new shows in the app yet, and SaladCloud cannot be
  chosen. Its card in Settings, its part of the GPUs page, the window that sends a run there, and its runs in the Runs
  list are written and tested with made-up machines.

  They come once the app can also go on with a run whose machine SaladCloud took away. What you can see: a long run name
  breaks into the next line on a phone and in a dialog, instead of running out of it. Runs on vast.ai work as before.
- **5.37.3: A message about a send says what is wrong.** The notification **A send to vast.ai needs you** carried only that sentence;
  now it has the reason, for example that a machine may still be billing. It is also ticked from the start for a notification channel that
  you add from now on. For a channel that you have already, tick it under **Settings**, **Notifications**.
  - The rest is groundwork for SaladCloud: the app's server can order a machine there, send a run and stop both. There is no page for it
    yet, so SaladCloud still cannot be chosen. Tested against a pretend SaladCloud only: nothing was rented for it.
- **5.37.2: More groundwork for SaladCloud.** Nothing changes in the app yet, and SaladCloud cannot be chosen. The part that sends a run
  to a SaladCloud machine, brings every file back to this PC and then stops the machine is in place, tested against a pretend
  SaladCloud only: nothing was rented for it.
- **5.37.1: Groundwork for SaladCloud.** Nothing changes in the app yet, and SaladCloud cannot be chosen. The part that orders,
  starts, limits and stops a SaladCloud machine is in place, tested against a pretend SaladCloud only: nothing was rented for it.
- **5.37.0: The reason a queued run did not start is on the screen.** The queue pauses when a run cannot start, for example because a
  Turbo LoRA belongs to another model. The new UI only said "Paused". Runs and the run's page now name the run and the reason.
  - For a rented machine the reason is also on its card under GPUs and in the Fleet queue on your PC. The PC needs 5.37.0 for that,
    the rented machine does not.
  - **Resume** tries the same settings again. To change them, remove the waiting run and queue it again.
- **5.36.3: headings in normal letters.** The classic UI shows its headings, groups and labels in normal letters instead of capitals. Nothing
  else changes.
- **5.36.2: A GPU stays listed when its driver leaves out a reading.** Some machines give no temperature or no load. The app then
  showed no GPU at all; now only that reading is missing. The Fleet no longer shows such a reading as 0, and a watch on it does
  not take it for 0. An empty GPU list now says why in `rulz_remote.py status`.
  - The SaladCloud image of 5.36.0 passed its first test on a real machine (RTX 3090): upload, a short training run and the download
    worked, but the GPU list was empty there. This change is the likely fix, and it was not tried on SaladCloud yet. SaladCloud
    still cannot be chosen in the app.
- **5.36.1: three fixes to the screens.**
  - GPUs: the disk bar under This PC was always empty. It now fills as far as the disk is used.
  - GPUs > Rent on a phone: the filters take the keyboard focus and keep it, Escape closes them, and the focus goes back to the Filters button.
  - Runs in a window between 700 and 900 pixels wide: Best likeness and the queue's Clear button are no longer cut off. A waiting run's
    buttons stand two by two there, and below 820 pixels the progress ring makes room (the percent stays).
  - Checked in a browser with made-up runs, not on a real phone or tablet.
- **5.36.0: An image and a connection for SaladCloud, for developers.** Nothing changes in the app, and SaladCloud cannot be chosen
  as a cloud yet.
  - Each release now also builds a ready-made image of the Trainer for SaladCloud (5.2 GB to download). It holds no models, keys
    or datasets, and nobody can connect to it without the key its owner sets.
  - `scripts/vast/rulz_remote.py --instance salad:GROUP` reaches a machine of a SaladCloud group that was started by hand: status,
    upload, start, log and download. It checks that it talks to the machine SaladCloud names, and it never starts or stops one:
    **such a group bills until you stop it in SaladCloud's Portal**, also when its run has ended.
  - vast.ai works as before. SaladCloud's connections and downloads are kept in a folder of their own.
  - Tested in Docker and with a stand-in for SaladCloud's connection. Not yet tested on a real SaladCloud machine or with a GPU.
- **5.35.1: fixes from a UI and UX audit.**
  - Removing one waiting run, from this PC's queue or the Fleet queue, asks first. It was gone at one click before.
  - A page opens at its top, and the keyboard goes on from it. The browser tab no longer keeps the name of a run you left.
  - On GPUs, an instance that trains is green and an idle one is grey. A key that is set is green, and warnings are amber.
  - A finished run's bar is green on every view. A run's settings show a list as plain values.
  - On a phone, the open view of a run is always in sight, and the picture viewer's counter stays on one line.
- **5.35.0: Workflows: a rented machine that is far too slow is replaced.**
  - The Trainer measures how fast a rented machine downloads the model. A download gets 10 minutes plus the time it takes at 20 MB/s, and
    never more than half of the hours you approved. A short pause does not count against the machine.
  - A machine that would need longer is deleted, and another one is rented: at most two in place of slow ones, and always within your limit.
    A machine that is not ready in time (25 minutes to start, 45 to install the Trainer) is replaced as well.
  - A training that has begun, or has saved anything, is never ended for this.
  - The run page names the slow machine, so you can put it on your ignored list. The Trainer does not do that by itself.
  - Tested without real rentals so far. Runs you rent a machine for yourself, outside a workflow, work as before.
- **5.34.0: NoRA, two new LoRA starts.** Both normalise the LoRA's `lora_down` (arXiv 2608.31036) and are off by default.
  - `lora_init: nora_init` does it once at the start; `lora_init: nora` does it in every use while training. The files are
    normal LoRAs.
  - They need a much lower learning rate: where a LoRA trains at 1e-4, try 3e-6 to 1e-5.
  - Not yet tested on real weights: race them against the default start. See
    [Training options](RulzTrainer-Training-options#adapter).
- **5.32.0: Samples and probes render the way Fizgig renders its previews.**
  - A new setup uses Fizgig's preview models, LoRAs, strengths, steps, CFG and samplers for MOSS-Image, Krea 2, Anima, Z-Image Base, FLUX 3 Klein, MiniMax H3 and SDXL. Likeness probes use the same, at Fizgig's preview size (1024 for most models). The full table is under [Samples](RulzTrainer-Training-options#samples).
  - **Setups you saved and runs you resume do not change.** A new **Preview recipe** choice in the Samples settings switches between *Fizgig* and *Classic*.
  - **Slower:** SDXL previews take 30 steps with guidance and no turbo LoRA (8 steps before), and larger probes take longer.
  - **New downloads at the first preview:** Anima Turbo, Z-Image Turbo or the distilled FLUX 3 Klein (gated: accept its license on Hugging Face once), and new LoRAs for MOSS-Image and MiniMax H3.
  - Do not compare likeness scores of a run with the new recipe and one without.
  - Checked against Fizgig's code with small stand-in models, and run on six of the seven real models (not FLUX 3 Klein) on a rented A100. Not yet compared picture for picture with Fizgig, and not tested on 16 GB cards.
- **5.31.1: Test LoRAs renders with the same model files as training.**
  - When a run left its model files empty and its turbo LoRA on *auto* (the defaults), a test took the whole model repo
    from Hugging Face and left the turbo LoRA out, but still used the few steps and CFG 1 meant for it. Such pictures can look unfinished
    and score lower than the LoRA deserves.
  - **Repeat older tests of such runs.** Models without a turbo LoRA of their own, and runs where you picked the
    files yourself, were not affected by the missing turbo LoRA.
  - A test that is continued after the update renders its older pictures again, so that the two kinds do not mix.
- **5.31.0: The Guidance LoRA is on for new Ideogram 4 setups.**
  - Picking Ideogram 4 on the page sets **Guidance LoRA** to ostris' unconditional LoRA (109 MB, downloaded at the first run). Choose *None* to switch it off.
  - Saved configurations keep their own choice, so their previews do not change. Do not compare likeness scores of a run with it and one without.
- **5.30.0: Guidance LoRA for Ideogram 4 previews.**
  - Ideogram guides its samples with a second model that sees no prompt. The Trainer has one model, so the model you train did that pass, and previews could look distorted while the LoRA was fine.
  - The new **Guidance LoRA** setting (`guidance_lora`, advanced) can switch ostris' unconditional LoRA (109 MB, downloaded) or a file of your own on in that pass alone. It is never on in training.
  - It is off by default in this version, because it changes previews and likeness scores.
  - On a GPU (27 Dec 2026, base model, 6 prompts, 2 seeds, 20 steps, CFG 7) the pictures came closer to those with Ideogram's real second model in 8 of 10 pairs.
  - **Write Ideogram 4 sample prompts as full JSON captions.** A plain sentence can give a grey *Image blocked by safety filter* card on the base model, whatever it says: every plain prompt tried on 27 Dec 2026 did, a mountain lake too. Full JSON captions (style, background and elements filled in) gave pictures for most of the same prompts, not all.
- **5.29.2: Fixes from an audit.** *Rented machines:* a Stop that vast.ai accepts but does not carry out is sent again, with an alert.
  - One dropped connection in the last check no longer keeps a machine from being destroyed, and a machine that arrives late is used instead of billing unnoticed.
  - *Saves:* one checkpoint that can't be written (for example a full disk) no longer ends the run or a race with one configuration per GPU; it ends when three in a row fail.
  - *Speed:* datasets with many small pictures go up in one stream: 1,000 pictures took about 5 seconds instead of about 110 in our test. *Zips with a password* no longer sometimes wait 5 minutes on Linux before they unpack.
  - *Caches:* a different text encoder file is noticed, so the captions are encoded again (once for each encoder file with a name of its own). *Reports* read the whole of a resumed run.
- **5.29.1: Two fixes found by a trial on a rented machine.**
  - **Test images with a LoRA from Google Drive failed** on a rented machine at its first such test, with
    `No such file or directory` and `_test_text` in the message. The folder for the prepared prompts was never made.
  - **A run whose Training GPU was empty ended at once** with `device() received an invalid combination of arguments`.
    This happened when a PC without an NVIDIA GPU loaded settings that name one. Now the run trains on the first GPU:
    on this PC, on a machine you send it to, and in the Fleet queue.
- **5.29.0: A race fix, Save now and Sample now, and fixes found by comparing with six other trainers.**
  - **Races with one configuration per GPU (`race_parallel`) before 5.29.0 are not reliable. Please repeat them.** Each round of probes or samples overwrote the weights of every configuration except the one on the first GPU, when their LoRAs had the same kind and rank. That changed the scores of later rounds and the saved files. Relay races and races that train one configuration at a time were not affected.
  - **New:** *Save now* and *Sample now* on a running job, here and on vast.ai. `sample_sigmas` sets the noise levels of the sample pictures. `skip_unreadable_images` leaves broken pictures out of a run; without it, all of them are named before the model loads.
  - **Memory:** a step that ran out of memory is tried again from a clean state. Activation offloading needs less page-locked RAM and no longer lets the GPU run far ahead. *Keep attention outputs* works again with activation offloading or block swap on new PyTorch versions when the blocks are not compiled.
  - **Resuming:** loss watch, the held-out photos and the joined trigger word continue as they were. A fine-tune continued with fewer layers keeps what the first run trained, and Test LoRAs renders those layers too.
  - **Trigger words:** prompts the app wrote follow the trigger word, also one set on a dataset. Recipes name the next run's subject. LoRA Isolation names the class once where the caption clearly describes the subject.
  - **Rented machines:** a workflow step no longer ends with "An older version of the Trainer runs the rented machines" when two Trainer programs of this version hand over to each other.
  - **What behaves differently:** `.jfif` and `.jpe` pictures train, unless a picture of the same name lies beside them. When the run and a dataset both have a trigger word, a dropped caption becomes the dataset's word. With several resolutions or repeats, one loss watch round is a full pass through the dataset. The first start decodes each picture that has no cache once more.
  - Tested on the CPU only. The memory changes and the race fix have not yet been tried on a graphics card.
- **5.28.0: Datasets, LoRAs and caches from Google Drive.** Save a dataset to Google Drive as a zip, with a password if you want, and a rented machine downloads it from there instead of from your PC. The prepared cache can be kept in Drive for the next rental. A LoRA in Drive can be continued from and used for test images. Each file is shared by a temporary link while the machine downloads it, then the copy is deleted ([how it works, and who could see it](RulzTrainer-Cloud-and-remote#datasets-loras-and-caches-from-google-drive-5280)).
- **5.27.0: Fleet downloads can go to Google Drive.** Under *GPUs > Automation > Automatic downloads* you connect your Google Drive once, then choose per kind of file: this PC, Google Drive or both. Files go from the rented machine to Drive without passing through your PC, and the machine never gets your sign-in. A rental is destroyed by itself only after each file is proven to be on this PC or in Drive ([Downloads to Google Drive](RulzTrainer-Cloud-and-remote#downloads-to-google-drive-5270)).
- **5.26.3: An unexpected error no longer stops the Trainer from following stops.** The Trainer checks open rentals before it follows up on machines that have to stop. An error it did not expect in that check skipped the follow-up for every machine, for as long as the error lasted.

  Now it is recorded and the follow-up goes on. The render helper also refuses an instance id that is not a number, where it could take another machine before. The rest is groundwork for SaladCloud as a second cloud, which cannot be chosen yet: vast.ai works as before.
- **5.26.2: SaladCloud can end a run at a set time.** Nothing changes in the app, and SaladCloud cannot be chosen as a cloud yet. The developers' trial script has a new test: a schedule on SaladCloud's side ended a machine 3 seconds after the planned time, without a command from the PC, and the time could be moved while the machine ran.
- **5.26.1: The SaladCloud trial script and plan.** Nothing changes in the app. SaladCloud cannot be chosen as a cloud yet: a trial showed that it starts a container again after it exits, so a run there cannot end its own billing the way it does on vast.ai.
- **5.26.0: A workflow can train and test on a rented vast.ai machine.** In the Workflows window of RulZ AI Studio (launcher 1.62.0) the training step can run on vast.ai, within the price, the hours and the spending limit you approve ([Workflows](Workflows#training-on-a-rented-machine)).

  The Trainer rents one machine for the step, trains there, copies the saves to your PC, tests the LoRA on the same machine and deletes the machine once every file is proven to be here. If a file is missing the machine is stopped instead, and the message says what it costs and how to get the file.

  A stopped machine is only ever started by you, and one that you use for a run or a LoRA test of your own is left alone. Trainings and tests on this PC work as before. Tested against a pretend vast.ai, not on a real machine yet.
- **5.25.0: An outbid rental is no longer taken for a stopped one.** A vast.ai instance that waits for its GPU to come back (outbid, or its host restarts) starts again and bills by itself. The Trainer counted it as stopped. Now a send with *stop* or *destroy* keeps watching it, gives an alert after 30 minutes without an answer and asks vast.ai to stop it.

  Retry on such an instance says to wait until it runs. The rest is groundwork for training on a rented machine from a workflow in RulZ AI Studio, which cannot be chosen yet: a machine with an hour limit that it keeps by itself, and a delete only after every file is proven to be on your PC. Tested against a pretend vast.ai, not on a real machine yet.
- **5.24.5: Smaller latents on high-noise steps are no longer held back for nothing.** With `high_noise_downscale` on, Keel with its face gain at 0 (on runs with region maps), region sweeps and held-out photos kept every batch at full size, though none of them needs it.

  They no longer do. The log now names the step the small latents start after, says why other batches stayed at full size, and warns at the start of a run when a setting such as *Reduce the background sent through the model* blocks them all. Not yet tried in a real training run here.
- **5.24.4: The SaladCloud trial script's last tests work.** SaladCloud's own ssh does not start a shell, so the tests of a container's exit and of the disk got no answer. The script (`scripts/salad_trial.py`, for developers) now runs them over its own ssh server in the container, which passed every check, and it takes another machine when one cannot install that server. The plan has the answers so far. Nothing changes in the app.
- **5.24.3: The SaladCloud trial script goes on after a host key difference.** SaladCloud does not document how it writes the fingerprint of a machine's ssh key. The script (`scripts/salad_trial.py`, for developers) now knows the usual forms and compares every key the machine offers. If none matches, the report shows both sides and the trial goes on: it sends nothing secret. Nothing changes in the app.
- **5.24.2: The SaladCloud trial script is fixed.** Its first real run was refused before anything started. The script (`scripts/salad_trial.py`, for developers) now sends a start command that SaladCloud accepts, checks the project name and the ssh key before it creates anything, says why a request was refused, and is stricter about when it calls the machine stopped. Nothing changes in the app.
- **5.24.1: A finished workflow step no longer shows its copying one short.** In a workflow, the training step ended on "Copying the saves: 0 of 1" and the LoRA test on "Copying the test pictures: 39 of 40", though every file had been copied. Both now end on the full count. Nothing else changes.
- **5.24.0: Held-out identity has its own tile on a run's page.** When a run holds photos out of training (*Hold out N photos*), the Overview in the new UI shows a **Held-out identity** tile beside Likeness and Clarity: how much of the person the LoRA has learned on photos it never trains on, with the best score and its step. It updates after every region sweep. In a race it shows the highest configuration still in it.
- **5.23.0: RulZ AI Trainer can now test your LoRAs by itself when a run ends.** Switch on *Test the LoRAs when a run ends* (*Settings > This PC*, or the classic Queue section; off by default). The best, final and 2 newest saves are tested at strengths 0.8, 1.0 and 1.2, and once without a LoRA, before the next queued run starts.

  Your notification names the winner, or says no save beat the base model. Sleep or shutdown waits. Stopped and failed runs, video, races, fine-tunes, and block swap runs without a Sampling model are among those not tested; the app shows why. On existing notification channels, tick the two new events. This PC only, not vast.ai. Not yet tried on a real GPU or phone.
- **5.22.0: Paint over parts of a photo that training should ignore.** Press *Ignore areas* on a picture in the new UI and brush over a watermark, a hand or another person. Painted areas add nothing to the training loss, and your photo is never changed.

  The model still sees them as context, so nothing is guaranteed. The areas follow crops, mirroring, set aside, folder copies and vast.ai sends; an instance whose Trainer is too old for them refuses the run until you update it. Masked photos are left out of identity loss, Element boost and Isolation pairs. Videos, edit pairs and regularisation pictures are not covered. Not yet tried on a real GPU or rented instance.
- **5.20.0: Caption embedding noise (Conditional Embedding Perturbation).** A new setting, *Caption embedding noise, CEP gamma* (`cep_gamma`, Dataset, Captions), adds a little random noise to the encoded captions while training, so the model memorises its pictures less. The value is a percentage of each token's size: 0 is off (the default), and OneTrainer, where the method comes from, suggests 2. Samples and probes never get the noise. It can vary per configuration in a race. Not yet measured on a real run.
- **5.16.0: Copy to ComfyUI now writes an info card.** Beside each LoRA you get `name.rulz.json` with the trigger word, strength, steps, CFG and any turbo or companion LoRA, and `name.preview.png`, a picture of what the LoRA was trained to make. The strength comes from your *Pick* in Test LoRAs; without one it says 1.0, not tested.

  The card holds no folder paths, prompts or scores, but the picture shows your subject, so take care with shared ComfyUI folders. Switch the card off where you set the ComfyUI folder. Not yet tried with a real ComfyUI or LoRA manager.
- **5.15.0: Notifications can now carry a picture and a link.** Each channel has two new boxes, *Send pictures* and *Link to the run*, both off. They add to the finished, failed and stopped messages: a small copy, without metadata, of the run's best probe (else its newest sample), and a link that opens the run over Tailscale.

  If a picture fails, the text still arrives. A picture leaves your PC: anyone who knows a public ntfy topic can see it. The old *Send pictures* box did nothing, so tick the new one if you want them. Not yet tried with real ntfy, Discord, a phone or a vast.ai instance.
- **5.13.0: Security and stability fixes from an audit.**
  - *Security:* the classic UI now checks the address it is opened under, as the new UI does, so a web page you visit cannot reach it by pointing its own name at your PC. **If you open it through a name of your own (a reverse proxy, `mypc.fritz.box`, a full Tailscale name while the trainer runs without `--tailscale`), add that name to `RULZ_ALLOWED_HOSTS`;** the refusal says so.

    `localhost`, IP addresses, this PC's short name and a page published with `--tailscale` work as before. The render helper no longer opens files on this PC, or on a network share, that a rented instance names, and a score spreadsheet holds no formulas.
  - *Files that are busy for a moment:* the queue, webhook and ComfyUI settings, helper presets, look marks, uploaded datasets and their passwords, and the lists of hidden runs are no longer emptied when another program (a virus scan, a backup) holds the file while the app reads it. A damaged file is kept aside, and a move of the storage folder that was interrupted can be resumed.
  - *Runs and Fleet:* one damaged record, or one instance that sends numbers or text that make no sense, no longer stops the Runs list, the Fleet or the import of the other runs.
  - *Training:* a changed weight decay or beta takes effect on resume (Prodigy+ keeps its saved betas), and a value that cannot work, such as a negative or infinite one, is refused before the start. A setting where infinite means "off", such as Hull's clip, still takes it.
  - *New packages:* with transformers 5.27, which a new install gets, FIBO Edit, MiniMax H3's reference pictures and LTX-2.5's text encoder did not load. They do now.
  - *Classic UI:* **Upload to Hugging Face** in the model card window works again.
  - *Render helper:* **update the app on this PC and on the instance together**, as both must agree on what a render job holds.
  - The web build tools are newer (Vite 7.3.8, Tailwind CSS 4.1.18), which closes two security notices. The README, the docs and this wiki were checked against the code.
  - Tested on Linux and Windows with small stand-in models, not in a training run on a real model or on a real instance.
- **5.7.0: Test your LoRA together with others.** Test LoRAs has a new *Also load* list: up to four other LoRAs, each at its own strength, on in every picture, including the column without your LoRA. Results and exports show each file and how many of its layers matched.

  A partial match warns, and a file that matches nothing stops the test. It works on this PC with one GPU only. Also fixed: with a separate sampling model, the turbo and sample LoRAs are now switched on in tests, second-GPU probes and remote rendering. Not yet tried on a real graphics card, so compare one result with ComfyUI.
- **5.6.0: You are warned when a GPU is already in use.** If ComfyUI, a game or another program holds 2.5 GB or more of a GPU your run will use, you are told which GPU and how much before the start, and in the run's log, also for queued runs.

  The run still starts. Change the number, or set 0 to turn the warning off, under *Settings > This PC*. Sends to vast.ai are not checked, and right after the app's own work ends a GPU is not checked for half a minute. Not yet tried on a real GPU.
- **5.5.0: Test LoRAs now suggests a file and strength.** Each column also says how many pictures kept the framing the prompt asked for, whether they turned soft and whether one copies a training photo. A *Suggested* line under the winner advises which to take and what was not checked; the winner is still the highest likeness.

  New tests also render once without the LoRA, and the test says when no save beats it. Older tests open as before. The copy check downloads about 99 MB the first time. Tried with stand-in models only, not yet on real pictures or a GPU.
- **5.4.0: Clean up a dataset without leaving the page.** In the new UI you can filter all pictures by caption text, or show those without a caption, flagged by Check, or set aside. *Set aside* moves one picture and its caption out of training; *Undo* or *Restore* brings it back, and nothing is deleted or overwritten.

  Check dataset also lists repeated captions, captions that are probably too long for the model, and words found in nearly every caption. When a picture shares its caption file with a video or sound, moving it out now leaves a copy of the caption behind. Not yet tried on Windows with locked files or network drives.
- **5.3.0: Your PC stays awake while the Trainer works.** On Windows it no longer goes to sleep by itself during training, a running queue, LoRA tests, vast.ai runs, sends and downloads, or while Render on this PC is switched on. Waiting runs in a paused queue do not count.

  The screen can still turn off, and the sleep button and lid work as before. It is on by default, with a switch in *Settings > This PC* and in the classic Monitor's *Queue* section. A vast.ai download on its own now postpones your *When the queue is empty* action, with a new countdown when it ends. Not yet tried on a real Windows PC.
- **5.2.3: A rented instance no longer stops in the middle of a LoRA test.** With *Stop this vast.ai instance when the runs are done* on, the instance looked only at training runs, so a LoRA test or a *Score sample folders* run longer than three minutes could be cut off.

  Both now hold the stop off, and the three minutes start when they end. The Fleet also no longer sends the next queued run to an instance whose GPU a LoRA test is using. Not yet tried on a real instance.
- **5.2.2: Less graphics memory and RAM at the peaks, with the same results.**
  - *Before training:* reading captions keeps only the layers a model uses (FLUX.2 Klein, FLUX.3, Z-Image, Krea 2, FIBO, P-H3), and a still picture through the Wan and Qwen-Image 2.1 VAEs keeps no video cache.
  - *Loading:* a Wan 2.2 file is converted one layer at a time instead of whole, which matters most for the two A14B experts.
  - *Training:* a step that ran out of memory lets go of its tensors before it is tried again, extra copies of the model made for sampling on other GPUs go when sampling ends, the body score's models wait in RAM between scoring rounds, and a resumed run keeps no second copy of its optimizer.
  - *Elsewhere:* LoRAs loaded for samples stay in half precision, and merging, extracting, the copy check, the test grid and PDF exports and the training maps need less RAM. An export that fails part way now leaves the old file in place.
- **5.2.1: Google Colab: a tampered run package can no longer delete other folders.** The notebook now checks every dataset name in the package before it deletes or downloads anything, and refuses one that is not a plain folder name (`..`, a path, a drive letter). Packages made by the app work as before. A new Colab session picks up the fix by itself. Not yet run on real Colab.
- **5.2.0: FLUX.2 Klein 9B samples as Fizgig does.**
  - Picking the model now sets the distilled Klein (`black-forest-labs/FLUX.2-klein-9b-fp8`) as the sampling model, so samples render in **4 steps at CFG 1**. It is a gated download of about 9 GB: accept its license once on Hugging Face, on top of Base's.
  - Clear the sampling model to sample on Base, now at **40 steps, CFG 4.5** (was 20 at 3.5) with Fizgig's negative prompt when yours is empty. A full fine-tune always samples on the model it trains.
  - The steps and CFG follow the sampling model unless you changed them. Saved configs keep their sampling model, steps and CFG. Tested with one prompt on an RTX 4060 Ti (16 GB): a clean 1024 x 1024 picture in about 19 seconds at 8.9 GB, with a LoRA attached.
  - Not yet tried in a full training run.
- **5.1.0: Train on Google Colab.** **Google Colab** on Train packs the run into your Google Drive, a notebook in your browser trains it on a Google GPU and saves to Drive as it goes, and **Copy to this PC** brings it back. When Colab ends the session, *Run all* again goes on from the newest saved state. Not yet run on real Colab. See [Google Colab](RulzTrainer-Cloud-and-remote#google-colab-510).
- **5.0.0: The new UI is what opens now.**
  - The trainer's address (http://127.0.0.1:7870), the launcher and the tray icon open the new UI. The classic UI is still there, at `/classic`: **Open the classic UI** in the new UI's gear menu goes to it, and the button in the classic header, now **Back to the new UI**, returns.
  - Runs, datasets, the queue and saved configs are the same in both. If you reach the trainer through a name of your own (a reverse proxy, say), add it to the environment variable `RULZ_ALLOWED_HOSTS`: both UIs answer only to `localhost`, IP addresses, this PC's short name, its Tailscale name (when started with `--tailscale`) and the names listed there.
- **4.170.6: Faster CAME, Prodigy + Schedule-Free and LoRA averages.**
  - The two optimizers step a LoRA's tensors of one shape together instead of one by one, which takes far fewer operations per step. A seed soup, *Average now* and post-hoc EMA work on small matrices instead of each layer's full weights when all files are LoRAs of a moderate rank.
  - On an RTX 5060 Ti with made-up weights, a step over a rank 16 LoRA of 1,444 tensors went from 407 to 28 ms with CAME and from 522 to 24 ms with Prodigy + Schedule-Free, for about 0.2 GB more memory during the step, and an average of 8 files from 2.2 to 0.4 s.
  - The result can differ from before by rounding. Not yet tried in a training run on a real model.
- **4.170.5: Faster start, lists and pages, from a speed audit.**
  - *Start:* the first page is ready sooner, because the WebUI no longer loads PyTorch's compiler or compiles its own code again at every start.
  - *Runs, Test LoRAs and Intruder reduction:* a long list of runs opens in a fraction of the time, as the settings and status of runs that did not change are not read again.
  - *Monitor and Charts:* much less work every second on a long run, and the Compare page's step slider follows the pointer.
  - *Before training:* a photo used at several resolutions, or for its crops and masks, is decoded once, and the identity loss no longer searches your reference photos for faces twice.
  - *vast.ai:* a folder of small files sent through a Hugging Face bucket no longer waits 5 seconds per file, and the Fleet's regular look reads far fewer run records. What is trained and shown stays the same.
- **4.170.4: RulZ AI Trainer Optimizer shows a saved dataset check about two seconds sooner.** Reading the check no longer loads PyTorch. Training is unchanged.
- **4.170.3: FLUX.2 Klein 9B previews work again.**
  - Its automatic turbo LoRA turned every sample and likeness probe into a field of paper-like scraps, even before the first step, so faces and bodies got no score and the best checkpoint could not be picked.
  - *Auto* now uses no turbo LoRA for Klein 9B, and a new setup samples at **20 steps, CFG 3.5**, which gave clean pictures from the same prompts and seeds on the real model.
  - Previews take longer: about 12 seconds per 1 MP picture on an RTX 5090, so probe every few epochs.
  - **A setup you saved before this keeps its 4 steps at CFG 1:** set samples and probes to 20 steps, CFG 3.5 yourself. For quick previews, set the distilled Klein as the sampling model (4 steps, CFG 1).
  - LoRAs you trained are not affected: the turbo LoRA was only on for previews.
- **4.170.2: Less repeated work, and PyTorch 2.16.**
  - *Run start:* the copy check keeps its photo descriptions with the dataset instead of making them again each run, the face and region analysis is faster, and only the text encoder that is needed is loaded.
  - *Training maps and region sweeps:* the predictions with the LoRA off are kept between captures, and a sweep holds less memory. *Averages of LoRA files* need about half the memory when the files are bf16 or fp16.
  - *WebUI:* the run list, Previous Runs, Test LoRAs, the dataset cards and the Fleet pages answer faster, and pages you are not looking at stop asking for news.
  - *Fixes:* the copy check and the SMPL-X body shape load again on PyTorch 2.16; the person mask was misplaced on training sizes above 1536 px (masks already made are not redone); Quit on the tray icon also ends what the server started while it was shutting down.
- **4.170.1: A changed learning rate takes effect on resume; Hull fixes, and a step-size race.**
  - (1) A resumed run now takes the learning rate you set (AdamW, AdamW 8-bit, Adafactor, Muon, NorMuon and CAME; with Hull, `hull_rho`), at the same point of its schedule, and the log says so; before, the saved one stayed without a word.
  - Automagic, Keel and Prodigy + Schedule-Free find their own rate and keep it.
  - (2) A race that has Hull only in its rows now needs the gold face scorer and the copy check too, as a race with Hull in its base settings already did: a saved race without them is refused at the start with what to set.
  - (3) Each Hull row logs its cap and fallback rates when it leaves a race; before, a row that finished or was dropped left no record. In a six-row Krea 2 race (one set, one seed) Hull tied AdamW again, a step of 1e-3 broke down for both, and OFT's earlier lead over a plain LoRA did not repeat.
  - The numbers are in `docs/keel-test-results.md`.
- **4.170.0: Automagic 5 catches up with ai-toolkit.**
  - (1) **One learning rate for every layer** is now the default for Automagic 5 and Keel 5, as in ai-toolkit, where separate rates for early and late layers could sink. A saved config that names **Separate rates by depth** keeps its value; one saved before 4.168.0 does not name it, so turn it on to go on as before.
  - A resume that merges the saved rates says so in the log.
  - (2) New: **Momentum** (`automagic_momentum`, off by default, `automagic5` only): each step follows an average of the last updates; 0.9 is ai-toolkit's value. It was better in one small synthetic test and worse in another and has not been tried on a real model, so race it against 0, at full length.
  - (3) A bf16 weight of exactly 0 can no longer get stuck (LoRAs here train in fp32, so no run met it).

</details>

<details><summary>Versions 4.160 to 4.169</summary>

- **4.169.1: Fixes from an audit.**
  - *Training:* a dataset with its own trigger word is no longer trained on the run's trigger word alone (caption dropout); the face-crop weight counts once however many resolutions you train, and leaves video clips alone; a mono clip's sound trains at its own level; LTX-2.3 trains the file you named, not another one beside it; an alpha, rank or timestep shift of 0 is refused before the start instead of training nothing; resuming a state from another job no longer deletes this folder's earlier states.
  - *LoRA files:* a seed soup of SDXL or Anima LoRAs loads again, and a LoRA file without an alpha continues at its real strength.
  - *Races:* the likeness spreadsheets pick the best step by the face that judged the run, and dropping the last racer by hand in a relay's last round ends the race.
  - *vast.ai:* Retry works after a refused start, an old failed send no longer stops the instance under a new one, a run on several GPUs never gets the same GPU twice, and long downloads survive scattered connection drops.
  - *Pages:* a run downloaded from vast.ai shows its status and pictures, the Wizard keeps every racer of a loaded race, the Guide no longer sets a checkpoint limit that deletes older saves when you save by epochs, and saving Settings no longer empties the after-queue command.
  - Many smaller fixes as well.
- **4.169.0: A late taper for the self-tuned learning rate.**
  - For Automagic and Keel, which ignore the learning-rate schedule: **Late taper** (`automagic_taper`, off by default) lets the rate fall smoothly over the last part of the run, 0.25 for the last quarter, so the weights settle.
  - It ends on Min lr, or on a rate of your own in **Taper to** (`automagic_taper_to`), which may be below Min lr. Most useful with a high Min lr, which holds the rate up to the last step otherwise.
  - Give the run enough steps: the taper takes learning away from the last ones. It has not been tried on a real model. A resume goes on from the tapered rate, the Learning rate chart shows the fall, and it can be raced.
  - The last step's rate is now always on the Monitor, where it could be up to 19 steps old. See [Training options](RulzTrainer-Training-options#controlling-the-self-tuned-rate-4240).
- **4.168.0: Keel 5: a history gate, and its learning rates on show.**
  - (1) **History gate** (`keel_history`, off by default, `keel5` and `keel5_fb` only) gives a smaller step to weights whose direction flips from photo to photo and leaves the ones that keep moving the same way alone.
  - Unlike the consensus gate it works at gradient accumulation 1. It has not been tried on a real model; in two small synthetic tests it did not help, so race 0.5 before relying on it.
  - (2) Automagic 5 and Keel 5 run more than one learning rate on a LoRA (the early and middle layers, and the late layers), and until now the Monitor showed only their average.
  - The **Learning rate** tile now names them, a **Learning rate** chart draws a line for each, and the log writes them every 100 steps. It also works for *Automagic lr groups* `by_type`, and Automagic 3 and Keel 3 get the chart for their one rate.
  - (3) **Separate rates by depth** (`automagic_depth_rates`, on by default) can be switched off for one rate everywhere. All of it can be raced. See [Training options](RulzTrainer-Training-options#learning-rate-and-optimizers).
- **4.167.0: The workflow's LoRA test gives each picture its scores.** The Face, Body and Combined score of every test picture now reach the Workflows window of RulZ AI Studio, which shows them in its result. Nothing changes in the Trainer itself.
- **4.166.0: Samples and probes in cards of their own.**
  - On a run's Overview in the new UI, the newest samples and the newest probes now sit in two cards, **Samples** and **Probes**, instead of one *Newest pictures* card.
  - Each card folds away on its own with the arrow beside its title, and the page remembers which is folded, so you can keep the probes in view and hide the samples (or the other way round).
  - Each card shows its own step and picture count, has its own *All pictures* button, and says on its own why it is empty (for example *Probes appear after the first probe.* while the samples are already there).
  - The cards stand side by side, in the right-hand column in a window 1,856 px or wider, and one under the other on a phone. Checked in a browser against the repo's made-up runs and by the web UI's 1,484 tests; not yet watched on a real training run.
- **4.165.0: Workflow steps without the window.**
  - The workflows of the coming RulZ AI Studio can check a dataset, train a LoRA and test it in the background on this PC. A workflow's training waits while your own run, a LoRA test, a Score sample folders run or the runs waiting in your queue come first, and it shows in Runs like any other.
  - Settings that need reference photos (likeness probes and the like) are switched off for it, with a note. The Trainer no longer restarts a workflow's run by itself after it ran out of memory, and a LoRA test can keep the pictures it already made when it is run again.
  - Nothing else changes in the app, and there is nothing new to use until the workflow screens come.
- **4.164.0: A Min lr you set is a hard floor.**
  - With Automagic 3, Automagic 5 or any Keel, a Min lr (`automagic_min_lr`) at or above the start learning rate used to drop to a fifth of the start without saying so in the WebUI, so a run with Min lr 1e-4 and a start of 1e-4 could sink to 2e-5.
  - Now only the default floor (2e-5) gives way like that, so a low start rate such as the Ideogram 4 recipe's 1e-5 can still go down. A floor you set holds, and when it is above the start the rate starts on it.
- **4.163.0: Automagic 3 and Keel3 step a LoRA's tensors in batches too.**
  - Tensors of one shape now go through Automagic 3's step together, as Automagic 5's have since 4.162.0: each tensor's second moment, clip, sign window, vote and lr in one set of batched GPU operations per shape, and the group lrs nudged with a few combined operations instead of two per tensor.
  - Counted on CPU for a LoRA of 600 tensors, a step dispatches about 3 operations per tensor with `automagic3` and 6 with `keel3`, down from about 50 and 55, and still reads nothing back from the GPU.
  - In fp32 the batched step is the per-tensor step exactly; in bf16 only the random rounding draws differ. Tensors over a million elements keep their own step. Not timed on a GPU here yet.
- **4.162.0: Automagic 5 steps a LoRA's tensors in batches.**
  - Tensors of one shape (a LoRA's down and up factors of each size) now go through Automagic 5's step together: one set of batched GPU operations per shape instead of one set per tensor, which took about 160 operations per tensor.
  - Counted on CPU for a LoRA of 600 tensors, a step dispatches about 3 operations per tensor with `automagic5` and about 6 with `keel5`, against about 50 with `automagic3` and 55 with `keel3`.
  - Tensors over a million elements keep their own step. Same maths; only the random rounding draws differ. Not timed on a GPU here yet.
- **4.161.0: Keel5 runs on Automagic 5's fused kernels, and Automagic 5 stops waiting on the GPU.**
  - Automagic 5's other step (the one Keel5 always used) added each weight matrix's new direction with a GPU number as a scale, which made the GPU stop and report back twice per matrix every step; it now multiplies instead.
  - Keel5's gains and its final cautious mask now run inside Automagic 5's fused Triton kernels (on a CUDA GPU with Triton), so a `keel5` step launches about a third fewer GPU operations, and Keel's two kept-share log lines read the GPU once per line instead of every step.
  - A `keel5` step still costs more than a `keel3` step: Automagic 5 does more work per weight. Not timed on a GPU here yet.
- **4.160.0: Three Keel5 fixes from how Automagic 5 works.**
  - A lookahead pull now shrinks Automagic 5's record of recent moves by the pull's share and drops its bf16 remainder, so its learning-rate vote no longer reads moves the pull undid.
  - The cautious mask (`keel_cautious`) also runs on Automagic 5's final update, as its rotation can flip a sign after the first mask; the log says how much of the update it kept.
  - Automagic 5's stochastic rounding draws from its own random generator, seeded from the run's seed, so it no longer moves the training's global random stream. None of this has run on a real model yet.

</details>

<details><summary>Versions 4.150 to 4.159</summary>

- **4.159.0: Automagic 5 and Keel5 replace Automagic 4 and Keel.**
  - ai-toolkit's new Automagic 5 (`automagic5`) is in: an Adafactor step with each matrix's strongest direction rotated out of the way, and one self-tuned learning rate per pool of layers.
  - **Keel5** (`keel5`, and `keel5_fb` for the face and the body) is Keel on it.
  - Automagic 4, the first Keel and Keel (face + body) on it are removed, as ostris took Automagic 4 out of ai-toolkit as not working right: a config or training state naming `automagic4`, `keel` or `keel_fb` loads as `automagic5`, `keel5` or `keel5_fb`, and Automagic 4's four settings are dropped.
  - Automagic 5 is experimental in ai-toolkit and none of the new optimizers has run on a real model yet: race them against `adamw8bit`. Keel 3 is unchanged.
- **4.158.0:** Three things from AkaneTendo25's MiniMax H3 work in musubi-tuner.
  - **Block swap** takes far less locked RAM: PyTorch rounded every pinned weight up to the next power of two, so an int8 MiniMax H3 block took 57% more page-locked RAM than its weights.
  - The weights are now packed into slabs, about 4% over the weights on H3 (3 to 9% in general), and the RAM check and the log line count the slabs.
  - **Feed-forward chunk tokens** (`ffn_chunk_rows`, experimental, MiniMax H3 models) runs each block's feed-forward a piece at a time and recomputes each piece in the backward, for less VRAM on long clips and large pictures.
  - **Audio preservation** (`audio_preservation_weight`, experimental, MiniMax H3) holds the sound a picture LoRA makes to the model's own, so training on pictures does not wear the model's sound down.
  - The two new options are not measured on a GPU yet. See [Models and memory](RulzTrainer-Models-and-memory) and [Training options](RulzTrainer-Training-options).
- **4.157.0: The safety stop on a vast.ai machine no longer stops a RulZ Music Trainer run.**
  - The small watchdog that stops an idle machine rented with stop or destroy counted only this app's own runs. When RulZ Music Trainer trained on the same machine while this app was closed, the watchdog could stop the machine in the middle of that paid run.
  - It now counts a Music Trainer training run, race, dataset preparation, encode or Try it as in use, and stops the machine only once those have ended too. A machine whose watchdog an earlier version set up keeps that one until the next send to it.
  - Tested with a fake machine only. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.156.0: Config files in any encoding.** A config saved as UTF-16 (Notepad's "Unicode", PowerShell's `>`) or in the Windows ANSI code page now loads. Before, it stopped with a `UnicodeDecodeError` when it held a letter outside ASCII. Adding the options a newer version has keeps the file's own encoding.
- **4.155.0:** **Prodigy + Schedule-Free** has a new opt-in option, `orthograd_per_row=True` (from adv_optm 2.6.7 via OneTrainer). With `use_orthograd`, it applies OrthoGrad to each row of a weight matrix on its own instead of to the whole tensor.
  - Its author suggests it for OFT and embeddings; it has not been tried on a real run here. OrthoGrad also no longer makes the GPU wait for the CPU on every tensor at every step.
  - See [Training options](RulzTrainer-Training-options).
- **4.154.0:** Three things from Fizgig's December changes.
  - **Ideogram 4.6** now downloads Fizgig's version 2 training adapter (rank 4, 21 MB instead of 85 MB). In Fizgig's comparison it kept more skin texture and followed the lighting better, while version 1 was a little ahead on likeness.
  - Version 1 can still be set as a file.
  - **Sample prompts** can say `{trigger}`: it is filled in with the run's trigger word, else the first word of the first caption, else it is left out with its comma.
  - **AVIF pictures** (`.avif`) now train like any other picture; before, they were skipped without a word. See [Training options](RulzTrainer-Training-options).
- **4.153.1:** The button **Send to RulZ Studio** in the Files list is now **Send to RulZ Render**, the new name of that app. It does the same as before.
- **4.153.0: A rented machine this computer never reaches stops itself.** Until now the safety stop on a vast.ai machine started only after this computer had connected and the trainer was installed there, so a computer that went off right after a rent left the machine billing. Machines rented with stop or destroy after the run now carry a timer from their own start-up. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.152.1:** Testing without interrupting you, for Send to as well: when a coding agent tests the app, Send to RulZ Render says so, and the launcher starts RulZ Render minimized, without taking the focus.
- **4.152.0:** Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes.
- **4.151.0: Charts by Time work for a run on vast.ai.**
  - On a vast.ai run's page, switching *Charts by* to **Time** left the Likeness and Loss charts empty with "The loss chart appears when the run starts.", while Steps worked: the run's training time was not passed on from the instance to the page.
  - It is now, so both charts draw by training time. A run that really has no training time recorded now says so, and to switch the charts to Steps, in place of the wrong message.
- **4.150.0: New UI: the page size goes from 75% to 110%.** **Settings > Display > Page size** now follows the RulZ design guide: a slider from 75% to 110% in steps of 5 (it was 50% to 100%), still 90% until you choose another size. Above 100% the whole page is drawn larger, for a smaller or far-away screen. A size under 75% kept from before now opens at 75%.

</details>

<details><summary>Versions 4.140 to 4.149</summary>

- **4.149.1: Nothing changes in the app.** The Trainer's copy of the RulZ design guide matches the guide again, now that the guide uses the new UI as the standard look for every RulZ app.
- **4.149.0: A Steps / Epochs choice for each "every N" setting.**
  - The one *Count saves, samples and probes in* is gone: *Save every N*, *State every N*, *Sample every N*, *Probe every N*, the training maps' *Every N* and *Region sweep every N* each have their own (two buttons inside the tile in the new UI, a *Counted in* list on the classic page).
  - A config, draft or recipe from before keeps working: its one choice becomes each interval's (the training maps stay in steps, the region sweeps in epochs). An instance whose Trainer is older refuses such a run with "update it first" instead of counting the wrong unit.
  - **Runs: vast.ai runs can be ticked and removed with the rest**, 50 at a time; downloaded files stay unless *Also delete the files* is ticked, and nothing on an instance is touched; a downloaded vast.ai run you removed no longer comes back as an "Instance gone" row.
  - On a vast.ai run's page the "next look" line no longer moves the page up and down. Not tried: a real run counted in epochs on a GPU, removing real vast.ai runs.
- **4.145.1: Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself.
- **4.145.0: New UI: Guided, read as a first-time user.**
  - The third part of the last phase of the new look. What holds a run back is now one line that says what to do, with a link to the place that puts it right: with no dataset the ticket reads "No dataset picked yet. Add or tick one under Dataset." with *Go to Dataset*, where it used to list three errors in the classic UI's words.
  - The same goes for a run already going (*Open Runs*), a missing regularisation folder or model file (the link opens that setting), no reference pictures (*Go to Likeness*), and no pictures or captions (*Open Datasets*).
  - The check's own words are kept, folded under *What the check said*. With no dataset on the PC, the Dataset step says how to get one.
  - A message at the bottom right no longer opens over the Start button, a recommendation reads "Now 0.25 MP" instead of "Now 1 item", and the Help panel's topic is *Guided setup*, written from the steps as drawn.
  - Not tried: a person new to the app, a real run going on the PC, a real phone.
- **4.144.0: New UI: the keyboard and screen-reader pass.**
  - The second part of the last phase of the new look. The focus ring is two screen pixels thick again at every page size (it had been one since the page was drawn at 90%). The first press of Tab shows *Skip to the page*, which jumps past the rail.
  - With reduce motion on in the system or the browser nothing fades, slides, turns or pulses; a busy ring or bar stays drawn, still.
  - For a screen reader: a table or summary that scrolls by itself can be reached and scrolled with the keys, Runs and Compare keep their heading on a phone, the cards of Guided are headed one level under the page, a picture's button says the score or the word printed on it, and an empty search says so outside the list of results.
  - Not tried: a screen reader itself, Windows high contrast, Firefox, Safari and a real phone.
- **4.143.0: New UI: the light theme gone over screen by screen, and clearer field outlines in both themes.**
  - The first part of the last phase of the new look. Every screen was opened in the light theme at four window sizes and measured. The words an empty field shows are now dark enough to read in light (they were the browser's own grey).
  - Every field, drop-down, caption box and search box has a clearer outline, in the dark theme as well, so a field can be told from the page around it.
  - A red button that cannot be pressed keeps a label you can read (it was white on a faded red in light), and a greyed entry in a menu no longer greys the line under it that says why it is off.
  - A link under the pointer, the label of a setting that does not apply now, and the red button under the pointer in dark now reach 4.5:1. A run at step 399 of 400 reads 99%, not 100%, on the rail, the run page and the Runs list: 100% is shown only when the run is done.
  - Chart colours are unchanged. Not tried: Firefox, Safari, Windows, a real phone and a screen reader.
- **4.142.0: New UI: 90% is the page size until you choose one, charts follow the mouse at every page size, an old instance can be taken off the GPUs page, and a vast.ai run no longer stays Running for good.**
  - **Settings > Display > Page size** starts at 90% instead of 100%; a size chosen before is kept, 100% can be chosen like any other, and the button is *Back to 90%*.
  - On the GPUs page a card whose instance is **not on the account** any more (destroyed, or the rental ended) says why it is still listed and has a **Remove from this list** button, once the account was read without an error well after the instance joined the Fleet (until then the card keeps the plain *Remove from the Fleet* in its menu).
  - The card's **...** menu never showed two of its entries, *Favorite this machine* and *Remove from the Fleet*: each was drawn as a dividing line only, so an instance could not be taken out of the Fleet from the new UI; both are there now.
  - A run on record as running whose instance is out of the Fleet, or gone, stayed **Running** with **Instance gone** on the Runs page: nothing looked at it any more, and *Forget* and *Remove with downloaded files* refuse a run that is still going.
  - Such a run is now recorded as lost (listed as stopped), without an alert, and can be forgotten or removed; a row already stuck is put right the next time the list is read, also when vast.ai cannot be asked.
  - If the instance is added to the Fleet again while the run still goes, the run is taken up again. A chart's hover line and tooltip are under the mouse at every page size: below 100% they landed to the left of it, further the smaller the page.
  - Not tried on a real vast.ai instance, a real phone, Firefox or Safari.
- **4.141.0: Resolution step-up can follow the held-out photos.**
  - A new switch in the Resolution step-up block, *Step up on the held-out photos* (`step_up_holdout`, off by default, experimental), has the held-out photos' score decide when training moves to the next resolution and when it stops at the highest, instead of the likeness probes.
  - That score is what the model has learned of the person on photos it never trained on. The two counts in the block then count sweeps (one an epoch unless set otherwise), not probes.
  - Until now held-out photos and Resolution step-up were refused together, because a sweep is measured against a first sweep at one resolution; with the switch on, the sweeps read every picture at the highest selected resolution for the whole run, so one score runs through every stage (a sweep then costs what it would in a run at that resolution, also while the lowest one trains).
  - *Stop after N sweeps without a better score* is replaced by the count at the highest resolution. The likeness probes are still needed: if the sweeps cannot start or fail, the probes decide as before and the log says so.
  - A resume keeps the stage and its count. Not with *Step up resolution at each pull*, not in a race, and not for LTX-2.3, LTX-2.5, Wan 2.2 A14B or Ostris MGIT. Not tried on a real GPU yet: it is tested on small stand-in models only.
  - See [Training options](RulzTrainer-Training-options).
- **4.140.0: A job name that is taken no longer stops a run: the run is numbered.**
  - *Start*, *Add to queue* and *Send to vast.ai* refused a job name that an earlier run had used ("... already exists and holds an earlier run's files: pick a new job name"); a send failed that way at the instance's check, with the rented instance left running.
  - Now the run takes the next free name, `my_lora_001`, `my_lora_002`, ... (a name that already ends in a number counts on from it), and says so: in the message after the click, as a warning in the review before it, and on a send's card.
  - The name on the page stays as you typed it, and the earlier run's folder is never written into. Carrying a run on from one of its own training states keeps its name, as before.
  - On vast.ai the name is settled on this PC before anything is queued (against the Fleet queue and the runs of earlier sends, then at the instance's own check), also against instances that run an older release; a run that several instances could take, a part of a split race and `--overwrite` work as before, and a second send of a name whose first send is still on its way is still refused, so a click made twice never rents twice.
  - Names made by *Run again*, *Queue again*, several seeds and the check runs follow the same numbering (they were `_2`, `_3`).

</details>

<details><summary>Versions 4.130 to 4.139</summary>

- **4.139.0: New UI on a phone: far more of the screen is the page.**
  - In All settings on the Train page the title, the Guided / All settings switch and the search box now scroll away with the settings; they stayed put, so on a phone with two GPUs only about a quarter of the screen scrolled.
  - The GPUs and memory under the top bar are one line ("VRAM 0.0/16 - 1.2/16 GB - Mem 20/96 GB") instead of a row for each; tap the line to see every GPU's name, VRAM and load, and the browser remembers that it is open.
  - The Start bar at the bottom is lower. The Runs list scrolls its filters away with the runs. Nothing changed in a window 700 px wide or wider. Not changed: Compare and the Tests page keep their heads in place on a phone.
- **4.138.0: New UI: a page size slider, a picture size slider, cards that fold, and more from the owner's test round.**
  - **Settings > Display > Page size** draws the whole page at 50 to 100% in this browser, like the browser's own zoom: smaller shows more at once on a large monitor.
  - A run's **Pictures** tab has a **Picture size** slider (it replaces "Pictures per row"), and a picture that is not square is shown whole instead of being cut to a square.
  - Every card of a run's page (Overview, Charts, Pictures, LoRA files, Settings) has a small arrow beside its title that folds it away; a folded card stays folded on every run until you open it.
  - The run's progress says how long it has trained beside the time left ("12 min elapsed, 1 h 42 min left"). In **LoRA files** the best files show their step and likeness, read from the file itself, and say which best they are (Best, Best face, Best body, Best held-out); they showed a dash before.
  - A run on a vast.ai instance shows the likeness of its step files too. The **Timestep switches at a Lookahead pull** settings moved from Training > Optimizer to Training > Timesteps and noise, and say that they need Lookahead on and whether it is on now.
  - On the **GPUs** page an instance's card says which run is being sent to it and which step the send is on ("Step 6 of 8: Upload the datasets") in place of "No run going.", and the steps of every send are listed above the cards; before, the page looked idle until the run started.
  - The progress bars on those cards show their fill (they were empty). Limits: the page size and the folds are kept per browser; the elapsed time of a continued run counts from when it continued; on a vast.ai instance only the Best file gets its step and likeness, not Best face, Best body or Best held-out.
- **4.137.0: Remove on the Runs page can delete the runs' files too.**
  - The Remove dialog has a tick box, **Also delete the files of these runs**, off until you tick it.
  - Ticked, the dialog first says what would go: how many job folders and how large they are together, that the trained LoRA files, the sample and probe pictures, the saved training state and the logs are in them, and whether they go to the Recycle Bin or are deleted for good (Windows also deletes a folder for good when it is larger than the Recycle Bin's limit; a network drive and a Linux machine have no Recycle Bin).
  - Only a run's own job folder inside the runs folders is deleted. Kept, with the reason shown: a run that is running or waiting in the queue, a folder that holds other job folders, a folder that is a link to another place, and the downloaded files of a vast.ai run (those are removed on the GPUs page).
  - A LoRA you copied somewhere else (ComfyUI, an upload) is not touched. A run whose files could not be deleted stays in the list and is named. The classic Previous Runs tab has no such option.
  - Also fixed: in the dialogs opened from **Config** on the Train page (Save as a config file, Load, Save as a recipe) Cancel was pushed off the dialog's left edge and Save filled the whole row.
- **4.136.1: Remove on the Runs page works on everything you tick, and a removed run stays removed.**
  - Removing many runs at once showed an error and removed nothing: one ticked row that was only a job folder (a run with no saved record) made the server refuse the whole request.
  - And a run that was removed came back, as a folder row at once or as an "imported" run at the next start. Now every ticked run leaves the list, folder rows included, and stays out of it, also after a restart (the classic Previous Runs tab's Remove too).
  - Nothing in a job folder is touched. A removed run shows again when a new run is trained in its folder, and **Import old runs** brings back every run whose folder is still there.
  - A ticked run that is running stays, and the dialog says so. More than 500 runs can be removed at once. Not changed: a run of a vast.ai instance cannot be ticked; it has Forget and Remove in its own "..." menu, and neither is offered while the run still counts as running.
  - Also fixed: the **Add a training dataset** menu under the face and body reference boxes (Train, All settings, Likeness) was cut off at its left edge. Checked with the test suite (16 new tests) and in Chromium on made-up runs; not tried on Windows, with a real list of hundreds of runs, or in Firefox or Safari.
- **4.136.0: The rest of the new UI is at the new scale.**
  - The last of three parts of step five of the new UI's new look: Settings (notifications, what happens when the queue ends, the ComfyUI folder, Keys, the run records folder), the Help panel, the Ctrl+K search, the first-run guide, the picture viewer, the toasts and every dialog.
  - Nothing moved: the layout is the same. No style sheet of the new UI sets a text size of its own any more, so nothing is under 14 px anywhere.
  - That includes three texts outside the page that the earlier checks had not measured: the names in the phone's bottom bar (11 px before) and, in the narrow rail, the count on Runs and the percent in the ring (12 px before).
  - The small icon button (a setting's *(i)*, an instance's *...* menu, the small buttons of Compare, Datasets, the charts and the toasts) is 40 px to press instead of 28 px, without making a setting's line taller.
  - The first-run guide shows Guided's three pictures (character, style, object) on its *Guided or All settings* step, and its first step no longer says the places are "tabs along the top": they are in the left rail, along the bottom on a phone.
  - Fixed: in the picture viewer (a run's pictures, Compare, a test's page, a dataset's page) the Tab key left the viewer after its last button for the page hidden under it; it goes round inside the viewer now, like in every dialog.
  - The search box shows a thin accent line under its bar while you type in it. No request, setting or value changed.
  - Checked in a browser at window widths from 390 to 1,920 px (the bottom bar down to 320 px) in both themes against the repo's demo server, measuring the whole window (rail, bars, menus and panels included), with each dialog open but never confirmed, with the keyboard, and by 1,337 tests; no real key, token or notification address was saved, no real models, pictures or videos were shown, and it was not tried on Windows, in Firefox or Safari, with a screen reader or on a real phone or touch screen.
  - The classic UI is untouched.
- **4.135.0: The new UI's Datasets, GPUs and Send pages are at the new scale.**
  - The second of three parts of step five of the new UI's new look: Datasets (the list and a dataset's page), GPUs (your instances, Rent, Spend, Automation and their dialogs), Send to vast.ai, the Fleet queue's dialog and the folder browser.
  - Nothing moved: the layout is the same. The text is larger (nothing under 14 px; it was 11.5 to 13 px). A dataset's card is wider and shows its first pictures 120 px high (64 before).
  - In Send to vast.ai the parts of the plan (Datasets, Model files, Uploads, After the run, Cost) stand apart under larger headings.
  - Fixed: the GPUs page had worn a stray border and darker fill since 4.131.0 (it shared a style name with the Guided page's path of steps); the folder browser's list and path box were cut off at the right edge of its dialog on a desktop; a dataset's caption box showed keyboard focus only by a thin border colour and has the same ring as other boxes now; in the light theme the amber *!* mark in the Your run ticket was too pale.
  - No request, setting or value changed.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against the repo's demo server (made-up datasets, a made-up vast.ai account with three instances and offers), with each dialog open but never confirmed, with the keyboard, and by 1,332 tests; no real vast.ai account, instance, rent or send was used, no real photos, and it was not tried on Windows or on a real phone.
  - The classic UI is untouched.
- **4.134.0: The new UI's Compare pages are at the new scale.**
  - The first of three parts of step five of the new UI's new look: Compare, Blind compare, Your votes, Test LoRAs (the panel and a test's page), Average, Score sample folders and Pick this file.
  - Nothing moved: the layout is the same. The text is larger (nothing under 14 px; it was 11 to 13 px), the charts are taller (260 px, 210 before) with 14 px text on their axes, and the names at the ends of a chart's lines are 14 px too.
  - A test's page has the run page's header (a back button and the test's name as a large title), and its picture grid has wider columns that grow up to 320 px when the test has few, so two files are compared at a size worth looking at.
  - In the blind view the X and Y marks and the vote buttons are larger. In the side panels the title is the largest text, a section's heading comes under it, and tick boxes are 20 px (the browser's own 13 px before).
  - Also: a run at its last step no longer says *Time left unknown* while it saves.
  - Fixed: in the light theme the small line under the picked file's name in Pick this file was too pale. No request, setting or value changed.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against the repo's demo server (made-up runs, an experiment, votes, tests in every state and a scoring), with each dialog and side panel open, with the keyboard, and by 1,329 tests; no real test, scoring or averaging run was made with it, and it was not tried on Windows or on a real phone.
  - The classic UI is untouched.
- **4.133.0: The new UI's run page and Runs list are redrawn: a progress band with a ring, the key numbers as tiles, and each run as a row.**
  - The fourth step of the new UI's new look.
  - A run's page now opens on a **progress band**: a ring with the share done, the step (*Step 1,200 of 3,000*) and the time left, and beside it a tile each for the likeness (with the best value and its step), face and body, the loss, the learning rate and, on a run that measures it, the clarity.
  - The ring is green on a finished run, amber on one that ended by an error and grey on a stopped one, and it turns without a number while pictures are counted or cached. A run that waits in the queue shows a clock and when it starts.
  - The views (Overview, Pictures, Charts, Training maps, Log, Files, Settings) are a row of buttons with icons under the run's name; in every view but Overview one line with a bar keeps the step and the time left in sight.
  - Under the band come the notices, a race's racers, the GPUs, the newest samples and probes, and the likeness and loss charts side by side; in a window 1,856 px or wider the newest pictures stand in a column on the right.
  - The charts' text is larger (14 px) and the face and body lines have their own colours. On the **Runs** list each run is a row with a small ring, its progress, its state and its best likeness; the adapter, where it runs and when it started moved under the name.
  - The button that stops a run after the current step and saves the LoRA is now named **Stop and save** (it was *Stop*).
  - Fixed on the way: in the light theme a probe's likeness badge was dark text on a dark patch and the words of the green and amber badges (*Running*, *Paused*) were too pale, and a text box or a list reached with the keyboard now shows the same ring as a button (only its edge changed colour before).
  - Nothing a run reports was dropped and no request changed. On a phone the run's page now scrolls as a whole. Known limit: in a window between 700 and about 990 px wide the Runs table scrolls sideways, as it did before.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against made-up runs (the repo's mock server and its demo server, which has a made-up vast.ai instance), with the keyboard, and by 1,328 tests; no real training run and no real vast.ai instance was watched with it, and it was not tried on Windows or on a real phone.
  - The classic UI is untouched.
- **4.132.0: The new UI's All settings page is redrawn: a strip of sections, groups as tabs, and a tile for every setting.**
  - The third step of the new UI's new look. The list of sections down the left is gone: the eight sections are now a **strip of tiles** across the top, each with its icon and colour, its name, how many settings it holds and how many are yours; the open one is marked in red.
  - Under the section's title, its groups are **tabs** (*Memory and speed 19*, *Length and learning rate 8*, ...): press one to see its settings, press it again to fold it, or **Open all** for the long page.
  - Every setting is a **tile** with a large label, its control and its hint printed under it (the hint used to be behind the *(i)* button only), two or three to a row; a long prompt, a text area and the row editors take the whole row.
  - **Find a setting** at the top opens the search (Ctrl K).
  - Three controls are drawn instead of typed: small whole numbers (batch size, sample steps, seeds per probe) have a **minus and a plus button** beside the box, the **learning-rate schedule** is five small curves to pick from (Constant, Cosine, Linear, Rex, Restarts), and **warm-up steps** shows a small ramp of how much of the run it takes.
  - They set the same values as before; the minus button stops at 1 where 0 would mean nothing (a batch size of 0). In a window lower than 900 px (a laptop) the strip shrinks to icons with short names so the settings keep their room; on a phone the sections stay a list.
  - Fixed on the way: picking a setting of another section in the search put the cursor on it but showed the top of the section (on a phone it went to the section's title); it now scrolls to the setting, and the page around it no longer shifts up when it does.
  - No setting, value or request changed, and Guided is as in 4.131.0. An open group is longer than before because the text is larger and the hints are printed: the longest (Probes) is about two and a half screens at 1600 x 960.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against the Trainer's own server with a scratch dataset, with the keyboard, and by 1,310 tests; no training run was started from it, and it was not tried on Windows or on a real phone.
  - The classic UI is untouched.
- **4.131.0: The new UI's Guided page is redrawn: a path of steps, pictures and a "Your run" ticket.**
  - The second step of the new UI's new look. Train opens under the title *Train a LoRA* with the Guided / All settings switch beside it.
  - In Guided, a **path** runs across the top: one round icon per step (What, Model, Dataset, Training, Adapter, Likeness, Saving, Extras) with the step's value now under it (*MOSS-Image-Base*, *Not picked yet*, *2,000 steps*, *LoRA, rank 32*), an amber mark on a step that still needs something, and a Start flag at the end that says Ready or Not ready.
  - Press a step to go to it. The three goals (Character / person, Style, Object) are tiles with a picture, the five likeness covers are small figures, and each step is a card with its own colour and icon.
  - Recommendations are cards with a small drawing where there is one (picture sizes, crops, rank, steps, learning rate, batch size): the first three show, *Show N more* opens the rest, and **Apply recommended** is in the heading.
  - The summary is now a **Your run** ticket: the job name, the output folder folded under it (*Change* opens it), a row for each part of the run with a tick or an amber mark (press one to go to that step), *Show everything that will run* for the full list, the three estimates as tiles, and at the foot one line that says *Ready to start* or why not, then **Start**, **Add to queue**, **Config** and **Send to vast.ai**.
  - In a window narrower than 1,240 px, and on a phone, the ticket is a bar at the bottom that opens as a sheet; it now says *Ready* when only notes are left instead of showing the first note cut short.
  - All settings keeps its layout for now (the next version redoes it) but its text uses the larger sizes. No setting, value or request changed.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against the Trainer's own server with a scratch dataset, with the keyboard, and by 1,284 tests; no training run was started from it, and it was not tried on Windows or on a real phone.
  - The classic UI is untouched.
- **4.130.0: The new UI has a left rail, and everything in it is larger.**
  - The first step of the new UI's new look.
  - The top bar and the GPU strip under it are gone: a rail down the left side holds the five places (Train, Runs, Compare, Datasets, GPUs) as rows with an icon and a name, then a card for the run that is going (a ring with the percentage, the job name, the step and the time left; the queue shows as *2 queued* on Runs), then this machine's meters (each GPU's load and VRAM, memory, free disk space and, on a rental, the credit), then Search (Ctrl+K), Help, the theme switch and the settings gear.
  - Wherever a page uses the design's shared sizes, text is now 16 px and buttons and fields are 48 px high. In a window narrower than 1,240 px the rail shrinks to icons; on a phone the slim top bar and the bottom bar are as before.
  - The pages themselves are redone one at a time in the next versions, so for now some of them mix the old small sizes with the new large ones: the Runs table's cells are tighter beside the rail (its row menu stays at the right edge if the table has to scroll sideways), and a run's Overview puts its pictures under the charts in windows narrower than 1,856 px.
  - Checked in a browser at window widths from 390 to 1,920 px in both themes against the Trainer's own server and a stand-in with made-up runs; not yet tried during a real training run or on Windows.
  - The classic UI is untouched.

</details>

<details><summary>Versions 4.120 to 4.129</summary>

- **4.129.2: Groundwork for the new UI's new look.**
  - Nothing changes on screen yet. The new UI is getting a larger, easier-to-read design: a left rail in place of the top bar, 16 px text, 48 px controls, and a colour and an icon for each section of the Train page.
  - This version adds that design's sizes and colours to the new UI's style files (and to the suite's design guide) so that the next versions can switch it on one screen at a time, starting with the left rail.
  - The classic UI is untouched.
- **4.129.1: No more "terminate called without an active exception" after a finished run.**
  - A run that kept its weight average in system memory (*Weight average in system memory* on, or on auto with block swap) could end this way after "Done. Final LoRA": the LoRA was saved and the run counted as finished, but the process stopped with exit code -6.
  - The average's background thread still held its last update and freed it while Python was shutting down. It now lets go of each update as soon as it is done, and the run ends the thread before the process exits.
  - On the rented RTX 5090 where it was seen (block swap on, 4.128.0 to 4.129.0), 5 of 6 runs aborted before the fix and 0 of 3 after; untouched 4.127.0 did not abort there in 2 runs, and it was never seen on other machines.
  - See [Troubleshooting](RulzTrainer-Troubleshooting#terminate-called-without-an-active-exception-after-a-finished-run-41291).
- **4.129.0: A tidier Train page, and settings that cannot go together are greyed out.**
  - In the new UI's All settings, each large card (Optimizer, Regions and loss watch, Probes and the rest) shows a few main settings and folds the others into named groups, one line each with a short summary; a feature that is off shows only its switch, and the long descriptions moved into each setting's info button.
  - A switch or choice that the start checks would refuse with what is already set is greyed out, with the reason under it and a link to the setting that blocks it (for example Per-image learning rate with the prodigyplus optimizer).
  - Settings that used to fail only after the run had started (after the model download and load) are now refused when you press Start in the new UI, and by the trainer in its first seconds, before any download, for the classic page, the queue and rentals:
    - a model file format nobody publishes
    - BOFT, GLoRA or HRA on Krea 2's small text layer
    - blocks or target layers that select nothing
    - a race or resolution step-up with no probe prompt
    - smaller latents on Wan 2.2 image-to-video or Ostris MGIT
    - a split plan that does not cover the blocks
    - alignment layers out of range
    - LoRA Isolation with no trigger word
    - edit pictures on a model that cannot train edits
    - and optimizer numbers the optimizer rejects.
  - Train > Dataset has **Add from Hugging Face zip**, face and body references can take a ticked training dataset, and the MiniMax-H3-Image sample settings show only for that model.
  - An empty model file format saved by a Load now means the default instead of failing the run. See [Training options](RulzTrainer-Training-options#settings-that-do-not-go-together).
- **4.128.1:** **No false warning for MiniMax-H3-Image LoRAs made with ai-toolkit** (Merge LoRAs into the model). ai-toolkit, which Civitai's trainer runs, writes `minimaxh3image` as the model family in a LoRA's metadata, where the trainer writes `minimax-h3-image`, so merging such a LoRA into a MiniMax-H3-Image run warned that it might be for another model.
  - Family names now match whatever their dashes, dots and underscores. A side effect: such a LoRA in a MiniMax H3 (video) run is now refused as made for MiniMax-H3-Image, as the trainer's own MiniMax-H3-Image LoRAs already were.
- **4.128.0: Block swap takes less memory on the card.**
  - With block swap on, the card used to hold more than the trainer reports: copies of blocks that had already run stayed reserved until the GPU caught up, and the copying kept its own cache.
  - Now the card holds about what the trainer reports. On rented RTX 5090s with 14 of Krea 2's 28 blocks swapped (int8, 1 MP), the card went from about 14,450 to 11,990 MiB with the same loss.
  - Steps were 1.5% slower on a machine where swapping is cheap and about 5% slower on one where it is slow. Until five newer runs are recorded, Wizard plans made from earlier block swap runs with *Kept blocks* on auto swap a few more blocks than needed.
  - Not yet tried on Windows or on a 16 GB card. See [Models and memory](RulzTrainer-Models-and-memory#fitting-a-16-gb-card).
- **4.127.0: Two experimental speed-ups from recent papers.**
  - *Smaller pictures on very noisy steps* trains the noisiest steps on slightly smaller pictures once a run is a quarter done (the paper reports about 15% less time).
  - For nvfp4 on RTX 50 cards, a *stabilizer* keeps the most important part of each quantized layer in bf16, and *fused LoRA* runs the LoRA inside a new FP4 kernel, as the FourTune paper does (it reports up to 2.3x faster than bf16).
  - All are off by default and not yet run on a GPU. See [Training options](RulzTrainer-Training-options#memory-and-speed-settings-by-name).
- **4.126.0: Held-out photos by percentage, and two Keel lookahead settings.**
  - *Or hold out N% of photos* keeps a share of the set out of training (at least 10 photos, never more than a fifth). *Step up resolution at each pull* makes each Keel lookahead pull also move to the next resolution.
  - *Held-out gain to count* sets how much the held-out score must rise to count as a gain; 0 pulls back only when it did not rise at all. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **4.125.0: Reuse a dataset's cache on new vast.ai instances.**
  - Turn on *Save cache for reuse* for a Hugging Face zip dataset, and after a run the Trainer uploads that dataset's face analysis, region maps, latents and text features next to its zip, with the same password.
  - Later sends put the cache back first, so new instances skip that work. See [Cloud and remote](RulzTrainer-Cloud-and-remote#save-a-datasets-cache-for-the-next-instance-41250).
- **4.124.0: Save, sample and probe every N epochs.** A new setting, *Count saves, samples and probes in*, switches Save every, Sample every, Probe every and State every from steps to epochs. The Trainer works out the steps per epoch when training starts and the log says what it chose. Races still count in steps. See [Training options](RulzTrainer-Training-options#saving).
- **4.123.2: Warnings about merged LoRAs show on the Monitor.** When a LoRA you merge into the model before training fits only in part, has strength 0, is listed twice, or seems made for another model, the Monitor now says so, for rented runs too. Before, only the log did. How LoRAs are merged has not changed. See [Training options](RulzTrainer-Training-options#merge-loras-into-the-model-4680).
- **4.123.1: A warning when likeness scoring cannot start, and sturdier downloads of the scoring models.**
  - The small scoring models (InsightFace, MediaPipe, AdaFace, FaceNet, SSCD) are tried up to four times, switching between two download programs. If one still cannot be loaded, training goes on without those scores as before, but the Monitor now says so at the top, for rented runs too.
  - See [Troubleshooting](RulzTrainer-Troubleshooting#the-monitor-says-no-face-scores-in-this-run-41231).
- **4.123.0: Training maps, region sweeps and held-out photos for Ostris MGIT.**
  - See per region how much the LoRA has learned, on the training photos and on photos kept out of training, and where in the picture it acts. Run twice on the real model on a rented RTX 5090: the two runs agreed on the face to within 1 point, and from about step 700 only the training photos kept improving.
  - Not run yet on a second GPU. See [Training options](RulzTrainer-Training-options#ostris-mgit-41220).
- **4.122.0: Ostris MGIT (experimental).**
  - LoRA training for Ostris' new preview model, which is not a diffusion model: it writes a picture as a grid of codes and learns by guessing hidden ones. bf16 from 22 GB cards, int8 from 14 GB, nvfp4 below, block swap for smaller ones.
  - Run on the real model on a rented RTX 5090, and the LoRAs load in ComfyUI with Ostris' nodes. Settings that need noise are greyed out with the reason. See [Training options](RulzTrainer-Training-options#ostris-mgit-41220).
- **4.121.0: MiniMax H3 learns voices (experimental).**
  - Video clips with a sound track now train their sound together with the picture, and plain recordings (`.wav`, `.mp3`, `.flac`, `.m4a`, `.aac`, `.ogg`, `.opus`) train a voice with no video.
  - Clip samples are saved as an `.mp4` with sound. New H3 runs on clips with sound train it by default; set *Audio loss weight* to 0 for the old behaviour. A training state from an older version resumes without sound.
  - Downloading samples from a rental now includes sample clips. Not yet run on the real model. See [Training options](RulzTrainer-Training-options#minimax-h3-voices-and-sound-41210).
- **4.120.0: Module dropout.** A new setting, off by default, skips whole LoRA layers at random on each training batch and scales up the ones kept, which may help a small set that overfits. It can differ per row of a race. Not yet tried on a real training run. See [Training options](RulzTrainer-Training-options#module-dropout-41200).

</details>

<details><summary>Versions 4.110 to 4.119</summary>

- **4.119.0: Step limits per timestep type, and a LoRA at each switch.**
  - With Keel's timestep switching, the first two types can have a minimum and a maximum number of steps, and the LoRA is saved at each switch as `<job>_switch1_<type>_<step>.safetensors`, which Keep checkpoints never deletes.
  - Not yet tried on a real training run. See [Training options](RulzTrainer-Training-options#pull-back-on-held-out-photos-and-timestep-switching).
- **4.118.0: Pull back on held-out photos, and timestep switching.**
  - Keel's Lookahead can follow the held-out photos' subject score instead of the likeness probes (**Use held-out photos**), and can change the timestep sampling at its first and second pull, each with its own learning rate: for example `style`, then `logit_normal`, then `identity`.
  - Early stops wait for the last type. Both are off by default and not yet tried on a real training run. See [Training options](RulzTrainer-Training-options#pull-back-on-held-out-photos-and-timestep-switching).
- **4.117.0: Likeness scoring for RulZ Render.** A new command, `python -m rulztrainer.scorecli`, scores pictures against a person's photos (face, second face and body) on the processor. [RulZ Render](RulZ-Render#likeness-scores) 0.10.0 uses it to score LoRA tests. Nothing in training or in the WebUI changes.
- **4.116.1: Downloaded models shows Hugging Face models again.** On a vast.ai instance, *Downloaded models* and *Free disk space?* left out models downloaded from Hugging Face, because newer versions of its library keep the large files in one shared folder. They are listed with their real size, and deleting one frees that space. A file another download still uses is kept.
- **4.116.0: Send to.** A folder sent by the Training Captioner shows at the top of the page, in both UIs, with **Use as dataset** and **Dismiss**; your other datasets and settings stay. In the Files list, **Send to RulZ Render** copies one LoRA to ComfyUI as usual and then opens it in RulZ Render. Needs launcher 1.44.0 or newer. Not available on a vast.ai instance. See [Send to](Settings-and-Launcher-Updates#send-to).
- **4.115.0: Compare every racer's held-out score.**
  - A race with held-out photos gets a section of its own, **Held-out subject scores**: one line per configuration with how much of the person's starting error (face, hair and skin together) is gone on the photos kept out of training, at every sweep.
  - It is in **Monitor > Details**, in a vast.ai run's details and in the new UI's **Charts**, and follows the Steps / Time switch. Dropped configurations keep their own colour here.
  - No new setting. See [Region sweeps](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **4.114.0:** **The launcher tells you when a run ends** (launcher 1.43.0 or newer): a Windows notification and a line in its list for a run that finished or failed, on this PC or on vast.ai when the Fleet follows it. Runs you stopped and runs under a minute are not reported. Messages to ntfy, Discord and webhooks are unchanged. See [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **4.113.1: No lost queue or files after a crash.**
  - If the Fleet's state file is cut short or damaged (a crash or a full disk), the Fleet no longer starts over with an empty queue: it uses its backup copy (`state.json.bak`, written after every change), keeps the damaged file as `state.json.corrupt-<time>`, and if there is no good copy it refuses to change anything and says so, instead of erasing the queue, instances, races and watches.
  - A download from an instance that breaks off in the middle of a file no longer leaves a cut-off file in place of a good one: each file is written beside the old one and swapped in only when it is complete.
  - A pull no longer counts files that never arrived.
- **4.113.0:** The launcher (1.39.0 or newer) can stop this app: **Stop** on its page in the launcher asks the tray icon to quit. If a job is running, or the app does not say whether one is, the tray asks first on its own Yes/No box (**No** keeps it running). **Quit** on the tray icon now also asks when it cannot tell whether a job is running.
- **4.112.0: Held-out photos on the Monitor.**
  - **Monitor > Details** now shows the held-out photos as thumbnails under the held-out charts, each with its file name and its own score: how much of that photo's starting error (face, hair and skin) is gone at its last sweep, or *not swept yet*.
  - Click one to see it large. A run on a rented machine finds its photos by file name in the run's dataset folders; a photo not on this PC shows a placeholder.
- **4.111.0: Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 25 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. With `--tailscale`, your Tailscale address shows the *not running* notice instead of a 502 error. Then it ends anything the app started that is still running.
- **4.110.1:** The shared vast.ai machine lists (favorite and ignored machines) are safer when several RulZ apps save at once: an app that finds an old, abandoned lock no longer removes a lock another app has just taken, so a starred or ignored machine is not lost.
- **4.110.0: Tray icon instead of a console window.**
  - The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar.
  - Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while a training run, a LoRA test, a send to a vast.ai instance or a render on this PC is running, then stops the app and everything it started.
  - Starting it a second time opens the browser instead of a second copy. Output goes to `logs\webui.log` in the app's folder. A run picked up from an earlier WebUI keeps going after Quit.
  - With Tailscale on, the address shows an error page after Quit until the next start. The launcher's **Show console window** switch (or `--console`) brings the console back.
  - An install made before this version keeps the console until its next update. The tray menu also has **Open Tailscale address** when Tailscale remote access is on.

</details>

<details><summary>Versions 4.100 to 4.109</summary>

- **4.109.0: New UI audit fixes.**
  - A dataset now **warns when it has a `control` folder that is not set as its control folder** (those pictures would train as ordinary pictures);
  - Train shows the **edit-training note** under the datasets (with the warning when the model is not FIBO 2.0);
  - Guided says *This PC's GPUs changed* only when they really changed;
  - "Previous Runs" and "Fleet tab" are gone from the new UI's wording (run records, Runs);
  - the GPUs page loses its permanent *Back to the classic UI* button and its This PC card no longer repeats the GPU bar;
  - a run's Settings view calls the summary group *Job and output folder*.
  - **On a phone** the GPU bar shows every GPU without sideways scrolling and the Datasets folder path wraps. The classic footer's This PC / vast.ai picker is not carried over: the new UI has separate Start and Send to vast.ai buttons.
- **4.108.0:** **Z-Image Base previews and probes sample 30 steps** at CFG 4 (was 25), as AI Toolkit's Base template does; Turbo is unchanged.
  - **Two new start-check warnings**: Z-Image Base with int8 weights (reported to break Base), with int8_convrot (untested there), or with *auto* on a GPU of 10-22 GB where it would load as int8_convrot; and LTX-2.3 / LTX-2.5 runs where no training item has sound (stills or silent clips), since the LoRA may garble audio when you generate with sound.
  - Both are warnings only: the run still starts.
- **4.106.0: Clarity: how crisp the probe pictures are.**
  - Face and body scores say who is in a picture, not how sharp it is; every face and body probe now also gets a **Clarity** number (measured on the CPU, shown only: it never changes the best checkpoint, a race or the learning rate).
  - Run pages chart it with the no-LoRA picture as a dashed line, and a checkpoint more than 30% below the crispest at the same picture size is marked **Softer**. Races and Compare show it per run; **Measure clarity** adds it to finished runs and downloaded vast.ai runs from their saved probes.
  - Shown in both UIs, the run report and the likeness workbook.
- **4.105.0: The new UI has everything the classic UI has.**
  - Compare's **Test LoRAs** gains **Intruder reduction**; Send's bucket box signs in to Hugging Face, lists your buckets, makes a private one and saves your default; **Queue again** can queue on the Fleet (a plan of the uploads first); the Runs list has **Import old runs**; instance cards have **Open the instance's WebUI**.
  - The Train page's helper buttons sit beside the settings they check (Scan dataset, also in Guided; Analyse faces & preview crops; Preview reference faces; Check body references; Preview region maps; Download / verify model; probe prompt presets).
  - Every file and folder box has **Browse**, **Blocks** has one tick box per block with presets, the Training settings show the classic readouts and shortcuts (epochs, alpha, clean-end presets, sample size), Guided has **Suggest prompts** and the race editor has **Fill a grid** and the race-length line.
  - A GPU and memory bar sits under the top bar on every page; switching tabs keeps what each page showed (an open run or dataset, filters, lists) and refreshes it in the background; **Save as a config file** puts a bare name in `configs/` and adds `.yaml`; Send says where the upload confirm is.
- **4.104.0: vast.ai in the new UI.**
  - The **GPUs** place shows this PC and your vast.ai instances (state, price, run, disk, Trainer version), with **Rent** (offers that fit the run, favorite and ignored machines applied), **Spend** and **Automation** (the Fleet queue and its rules).
  - **Send to vast.ai** on Train sends the run to an instance you have or one you rent, with a preview of every setting that changes on the instance (a run set to train on the CPU trains on the instance's GPU, also in the classic Send), the uploads, the cost and what happens after the run (stop, destroy or leave it; destroy only once every result is downloaded, with the newest resume state).
  - Runs on an instance show in the Runs list and on the run page with live status and log, **Stop run** and **Download now**. From a phone: Stop instance and Stop run, with a confirm; rent, start, destroy and adding an ssh key only from a browser on the PC, and a destroy asks you to type the instance id.
- **4.103.0: Datasets (new UI).**
  - The **Datasets** place lists your dataset folders, added folders and Hugging Face zips (create one, add a folder by its path, add a zip with its password, which is never shown again), and each dataset has its own page, also opened as a side panel from Train's Dataset section.
  - Captions save as you type but never over a caption changed on disk meanwhile (**Changed elsewhere**: Use mine or Load theirs).
  - **Captions in bulk**: find and replace, or add a trigger word, with a preview and one undo. Upload in resumable pieces, Copy from a folder, Delete and Remove from list.
  - **Check** shows each finding next to its pictures, and near-duplicates can be moved out. The **Look filter** scans Face on the CPU and Body on the device set in Train; the Body scan waits while training, a test or scoring holds the GPU, and the classic Body scan now does the same.
  - Works on a phone.
- **4.102.0: Help and search (new UI).**
  - The manual rewritten into 67 help topics in 8 groups (the **?** button in the top bar, with a filter), and the full explanation of every setting behind its (i) button, Guided's included, with links to its topics and **Go to the setting**.
  - **Ctrl+K** (or the search button) finds settings, runs, places and topics; it only takes you there and never starts or changes anything, and a setting the current draft hides says where it is and why.
  - A short **first-run guide** (once per browser, again from Help > Getting started).
  - **Settings > Keys**: whether the Hugging Face token, the Civitai token and the vast.ai API key are set and where from, with Set and Remove from a browser on this PC only (never on a rented instance); a value is never shown, and a key from an environment variable cannot be removed there.
  - Help and search open full screen on a phone. The classic UI and its Help tab are unchanged.
- **4.101.0: Race review in Compare (new UI).**
  - **Compare configurations** on a race in Runs or on its run page opens one column per configuration (up to 12 columns, mixable with other runs): where each was dropped, and the winner's column continuing to the end; settings that differ show what each configuration changed.
  - For a Fleet split race, **Compare all parts** gathers every part from the Fleet records (new downloads also carry a split id).
  - A configuration's files work in all Compare tools: pictures, Pick this file, blind compare and votes (kept per configuration), Experiment statistics, Average (a soup of one configuration's files goes in its own column; a soup mixing configurations goes to the race's own files, with a note), Score folders, Test LoRAs (live races too; instance tests are refused when render settings differ) and the model card.
  - Actions that change a run (Continue, delete, rename) are refused for a configuration column.
- **4.100.0: Compare extras in the new UI.**
  - **Settings that differ** between the compared runs.
  - **Experiment** statistics for seed repeats: per arm runs, mean, SD, 95% interval, copy-limit breaches and framing kept, a dot and interval chart (with a table view), the difference to the baseline arm, the runs needed to settle a 3, 5 or 8 point gap, and pooled history; the same numbers and saved choices as the classic Experiments section.
  - **Average**: a seed soup made now on the CPU, a probe-selected soup run started from Compare after a check and a confirm (same start and queue checks as Start; files checked from their headers, files not on this PC or network paths refused), and post-hoc EMA of a run's step saves; a new file never replaces an existing one (`-2`, `-3`), and the classic Average now and EMA buttons do the same.
  - **Score folders**: score the pictures of runs and of typed folders on this PC (only read) against the references, results in `output/_compare`; while it scores on a GPU no training, queue or LoRA test starts there, and the classic Score button follows the same rule.
  - **Pick this file** gains **Model card** and **Upload to Hugging Face**: a plan first (repo, visibility, files, sizes), nothing sent before the confirm, one commit, never retried; a typed token is used for that upload only and never saved.

</details>

<details><summary>Versions 4.90 to 4.99</summary>

- **4.99.0: Test LoRAs in the new UI.**
  - On Compare, **Test LoRAs** opens a side panel filled with defaults: each run's file at the slider step (add more files, soups, or files from a Fleet instance), the first run's face and body probe prompts, seeds 1, 2, strengths 0.8, 1.0, 1.2 and the first free GPU, with a picture count and time estimate; two clicks to **Start**, on this PC or on a Fleet instance.
  - The results open on Compare: progress and **Stop**, a grid of prompt and seed by file and strength in the run colours, a scores table with the best strength and the winner, **Export** (grid picture, spreadsheet, PDF), **Blind compare** of two columns (votes shared with the classic page), and **Pick this file**, which opens that run's exact file with the strength noted (no rename; a file on an instance is downloaded to this PC first).
  - Instance tests are checked in the background every 10 s and downloaded once; a lost start reply reads "may have started", never "not started". Tests from the classic Test LoRAs tab show up too; both pages use the same start checks.
- **4.98.0: Blind compare and Your votes in the new UI.**
  - On Compare, **Blind compare** asks for side X and side Y (each a run and a step; one run at two steps works too) and shows their probe pictures pair by pair with the names hidden and the sides shuffled: **X better** (1), **Y better** (2), **Same** (3), **Both bad** (4, new: a loss for both), **Skip** or **Stop**.
  - The names show after each vote; a vote cast after **Show names** is kept but not counted.
  - **Your votes** (also on an empty Compare page) lists wins, losses, ties, both bad and share per run and step, how often the automatic scores agreed with you, and **Forget all votes**.
  - The votes are the same ones the classic Blind compare uses; its table gets a Both bad column. A votes file that cannot be read is now kept aside as `_votes.unreadable-<time>.json` in the Previous Runs folder instead of being replaced, and a vote is refused rather than saved when the file is busy.
  - Older versions ignore Both bad votes.
- **4.97.0: Compare in the new UI.**
  - Tick two to twelve runs on Runs and press **Compare** (or **Add run** on the page). Each run keeps its own colour and line style (the design guide's six run colours; runs 7-12 get a second row of charts).
  - One step slider moves all runs; the likeness, loss, identity and region charts lay the runs over each other, each with a **Table** of its values, and **On one scale** rescores the likeness probes as the classic switch does.
  - Below, one column of probe pictures per run at that step (a run with no picture there shows its newest earlier one, marked; a note when the runs used different probe prompts).
  - **Pick this file** on a run lists its saved files with the one at that step (or the nearest earlier) chosen, with **Download** and **Copy to ComfyUI**. A run whose folder is gone still shows its kept charts.
  - Race runs come to Compare in a later release.
- **4.96.0: Continue for a run trained on this PC, in the new UI.**
  - Runs and a run's ... menu offer **Continue** for a local run whose folder still holds a saved training state (`save_state` on): Train gets that run's settings, resuming from its newest complete state, with its job name and output folder; Undo puts the page back and nothing starts.
  - The note says the step it carries on from, that the final LoRA and the checkpoints of the steps it reaches again are replaced (older logs are kept as segment files), and when Steps must be raised because the run already reached them.
  - Not offered for fine-tunes and races (they keep no training states), a run on a network folder, or one that is running or waiting in the queue.
  - **Classic page fix:** after set-up on Krea 2, switching to Ideogram 4 and back now returns the previews to Krea 2's 8 steps / CFG 1 instead of keeping Ideogram 4's 20 / 7.
- **4.95.0: Several seeds as one run set, and rough estimates, in the new UI.**
  - **Run as** at the end of Experiment and of Guided can be **Several seeds**: type `1-4`, `1, 3, 7` or `+1` and the same settings run once per seed as `<job>_s<seed>`, grouped as one experiment.
  - **Start N runs** checks every seed first (one refusal and nothing starts), starts the first and queues the others at the front; **Queue N runs** adds them all. A race or resuming a training state cannot run as several seeds.
  - Text that does not parse turns the box red with a note, and Start and Add to queue stay off. Saving the config also writes `<name>.runset.json` beside it, so Load brings the seeds back (the classic page ignores that file).
  - The summary shows three rough **Estimates**: VRAM fit (from your own measured runs; the model-size table alone never says it fits), a time range from earlier runs with the same model, GPU and settings, and the disk needed against the free space; each says what it is based on, or unknown.
- **4.94.0: The new UI's Train page gets a Guided view, recipes and the probe noise check.**
  - A switch at the top of Train (Guided / All settings) opens **Guided**, the new UI's version of the setup Wizard, run by the same code: pick what you train (character, style or object) and, for a character, what the likeness covers; the app sets the values the Wizard sets by itself and lists every other recommendation with its reason and a **Use** button (**Apply recommended** takes them all as one Undo).
  - A value you set yourself is never changed unless you ask, and switching models moves only the app's own values. The experimental extras show a badge for how well each is tested and a **What is this?** panel.
  - **Recipes** start you from a saved set of settings: character, style and object are built in, and **Save as recipe** in the Config menu adds your own, one file each in the Trainer's settings folder (`recipes/`), without your folders, files, datasets, trigger word or any token.
  - **Check probe noise** beside Start runs the probe noise check of the listed LoRA files.
  - **Try the new UI** in the classic header now opens the new UI's start page. Wizard fixes, in both UIs: four faults in how the Wizard's steps followed the model are fixed.
  - Editing a dataset row's repeats or weight no longer rescans the photos. Known: from Ideogram 4 to Krea 2 the Guided view sets sample steps/CFG to 8/1 where the classic page keeps 20/7.
  - Several seeds as one run set and the time, disk and VRAM estimates come in a later release.
  - **No real training was run on this version.**
- **4.93.0: Fizgig's MiniMax-H3-Image training adapter by default.**
  - `training_adapter: auto` on MiniMax-H3-Image now downloads Fizgig's adapter ([ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter](https://huggingface.co/ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter), 0.15 GB) instead of ostris' v1, which still works as a file.
  - In Fizgig's check (by eye), a LoRA trained on 53 photos without it drew people as caricatures, and with it had photographic skin and a clear likeness; the two adapters have not been compared here.
  - Its 200 layers are the same layers, with the same sizes, as ostris' (which also trains the 8 token-refiner layers). Two fixes came with it: the trainer now reads adapter files with kohya-style layer names (without this Fizgig's file matched no layers), and Fizgig's file name is no longer refused as MiniMax H3's.
  - **Not yet loaded on the real model or run on a GPU.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.92.0: P-H3-Image and MiniMax-H3-Image fine-tunes keep the training adapter on.**
  - A full fine-tune of either model now keeps ostris' training adapter on, as MiniMax H3 fine-tunes do since 4.89.0: frozen while the model's own weights train, off for samples and probes, and never in the fine-tune's saved changes or the LoRA extracted from them.
  - Fizgig fine-tunes MiniMax-H3-Image with its training adapter on too, though with its own adapter (this trainer keeps ostris'); Fizgig has no P-H3-Image. The Wizard suggests the adapter for both models' fine-tunes.
  - Only Z-Image Base fine-tunes still train without one.
  - **Not yet run on real weights or a GPU, and neither model's fine-tune has been measured with or without it.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.91.0: vast.ai rentals install comfy-kitchen, so INT8 attention in samples works there.**
  - The opt-in `sample_int8_attention` setting (MiniMax-H3-Image samples and probes) needs the `comfy-kitchen` package, which no install put in, so on a rental it always fell back to normal attention with the warning "comfy-kitchen is not available".
  - The Linux installer (`install.sh`, which rentals run) now installs it as a separate step: if that fails, the install carries on with a warning, and `RULZ_NO_COMFY_KITCHEN=1` skips it.
  - It leaves the rental's PyTorch as it is. Rentals that are already running get it at their next Update. The Windows installer does not install it: `pip install comfy-kitchen` there.
  - **Not yet run on a real rental.** See [Training options](RulzTrainer-Training-options).
- **4.90.0: Free disk space on a vast.ai instance when you switch models.**
  - Picking a different model on an instance (Train page, Wizard card, or a typed path) now asks **Free disk space?** when other models are downloaded. It lists each with its size, with known models ticked, and **Delete ticked** removes them.
  - It never deletes what the new model or a queued run needs, scorers, tokenizers or the compile cache, or anything still downloading, and nothing is deleted while a run, LoRA test or probe is going.
  - The same list is on the Monitor and in the new UI's Settings, where **Ask when I change models** turns the question back on. Nothing changes on your home PC.
  - **Not yet run on a real instance**: tested on this PC posing as one. See [Cloud and remote](RulzTrainer-Cloud-and-remote#free-disk-space-when-you-switch-models-4900).

</details>

<details><summary>Versions 4.80 to 4.89</summary>

- **4.89.0: MiniMax H3 fine-tunes keep the training adapter on.**
  - A full fine-tune of MiniMax H3 now keeps ostris' v3 training adapter for the base you train (FL2VA or Ref2VA) on, as Fizgig does (its H3 adapter is always on, for LoRAs and fine-tunes alike): frozen while the model's own weights train, off for samples and probes, and never in the fine-tune's saved changes or the LoRA extracted from them.
  - The Wizard suggests it for H3 fine-tunes too. P-H3-Image and MiniMax-H3-Image fine-tunes are unchanged.
  - **Not yet run on real weights or a GPU, and no H3 fine-tune has been measured with or without it.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.88.0: Qwen-Image 2.1 fine-tunes keep the training adapter on.**
  - A full fine-tune of Qwen-Image 2.1 now keeps Fizgig's Qwen-Image 2.1 training adapter on, as Ideogram 4.6 (4.83.0) and Z-Image Turbo (4.86.0) fine-tunes do: frozen while the model's own weights train, off for samples and probes, and never in the fine-tune's saved changes or the LoRA extracted from them.
  - This follows Fizgig's trainer, which keeps the adapter on whenever it is ticked; Fizgig has no Qwen-Image 2.1 fine-tune preset or measurement, and the Qwen-Image 2.1 fine-tune results measured here in November 2026 were made without it.
  - The Wizard now suggests the adapter for Qwen-Image 2.1 and Z-Image Turbo fine-tunes too (Z-Image Base still none).
  - **Not yet run on real weights or a GPU.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.87.0: The Identity preset no longer wipes settings the page hides.**
  - Switching the Identity training preset on (classic Train tab or the new UI's Train page) now changes only the settings its recipe sets, and switching it off gives every setting back as it was.
  - Before, settings the page was hiding at that moment were lost both ways: a soup or noise file list typed while that run was off, sample start, end and reference pictures left from another model, the model link while Hugging Face was picked, and the FP4 backward-cache switch without FP4.
  - Also: with prodigyplus, switching the preset on and off no longer turns your own learning rate into 1.0 when you later leave prodigyplus; loading another config while the preset is on and then switching it off brings back the earlier config's hidden settings and model type too; a Civitai token typed in the model link stays.
  - Settings saved by an older version still switch off as before.
- **4.86.0: Z-Image Turbo fine-tunes keep the training adapter on.**
  - As Fizgig trains them, a full fine-tune of Z-Image Turbo now keeps Fizgig's Turbo training adapter on, as Ideogram 4.6 fine-tunes do since 4.83.0: frozen while the model's own weights train, off for samples and probes, and never in the fine-tune's saved changes or the LoRA extracted from them.
  - Z-Image Base fine-tunes still train without one (even with an adapter file set), as do the other models' fine-tunes. A Turbo fine-tune still loses Turbo's 8-step behaviour, so fine-tuning Base is still the advice.
  - **Not yet run on real weights or a GPU.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.84.0: The new UI's Train page works, with every setting.**
  - Open it with *Try the new UI* in the classic header, then **Train** (or http://127.0.0.1:7870/app/train).
  - *All settings* has eight sections with their sub-groups, the same show and hide and greyed-out rules as the classic Train tab, and a summary of what will run with its problems; **Start** and **Add to queue**; a **Config** menu (load, upload, save, download, Undo, reset, and moving the settings to and from the classic page); the dataset rows; the configuration race editor; and the model link with **Check** and the Civitai token box.
  - The settings you edit are kept on the Trainer itself, so a second tab or your phone sees the same ones, and the page works on a phone. On **Runs**, *Run again* opens a run's settings on Train under a new name.
  - Classic page: model-dependent settings now follow a Custom model path, a Load and a reload (in the Wizard too); a loaded config's model type stays with the run through Start and Save; a config naming a choice the page does not list (for example an unknown optimizer) no longer leaves the box empty; with a noise or soup run on, the Identity preset no longer sets Steps to 0.
  - Known: switching the Identity preset on still clears settings the page hides (a soup or noise file list typed while that run is off, for example); a fix is in review. The Guided view, recipes and the Wizard's steps come later.
  - **No real training was run on this version.**
- **4.83.0: Fizgig's Ideogram 4.6 training adapter, on by default.**
  - Ideogram 4.6 LoRAs and full fine-tunes now train with Fizgig's adapter (`fizgig_ideogram_4.6_training_adapter.safetensors`, 85 MB, from ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter), as Fizgig 9.9.5 does on every preset: *Training adapter: auto* downloads it, it stays on at strength 1 while training, is off for samples and probes, and is never in your LoRA or in a fine-tune's saved changes.
  - Fizgig's own test (24 photos of one person): close-up likeness at epoch 20 was 81.8 with it and 71.4 without, and skin kept its texture instead of going smooth; the two met by epoch 70.
  - Set *Training adapter* to *none* to train without it; ostris' adapter still works as a file. LoRAs with kohya-style Ideogram layer names (as Fizgig saves them) now load too.
  - A 4.6 run started on an earlier version and resumed on 4.83.0 gets the adapter from that point on. Other models' fine-tunes still train without an adapter.
  - **Not yet run on real weights or a GPU.** See [Training options](RulzTrainer-Training-options#adapter).
- **4.81.0: Better MiniMax-H3-Image previews.**
  - The model is tuned for 16 MP pictures and renders badly at 1 MP (community reports). Picking the MiniMax-H3-Image family now sets samples to 16 MP and probes to 2048 px, both saved at half width and height (new setting *Save samples at 1/n size*, `sample_downscale`).
  - The log warns when samples or probes are not at the model's 6 steps. A new *Sampler (H3 Image)* option adds an LCM-style sampler next to Euler, which stays the default. Not yet run on the real model: render time and the LCM look are unmeasured.
  - See [Training options](RulzTrainer-Training-options).
- **4.80.0: Faster Keel and Automagic 4 fine-tunes.**
  - A full fine-tune with Automagic 4 or Keel now updates large weights in bigger pieces (16M numbers instead of 4M), with fewer GPU calls per step. LoRA training is unchanged.
  - A new setting, *Compiled fine-tune update* (`automagic_compile_slabs`, off by default), compiles that update with torch.compile. On an RTX 5090 Krea 2 fine-tune, the optimizer step on the biggest windows fell from about 130 ms to about 73 ms, and the whole step was up to 5% faster.
  - Peak memory and loss were unchanged. The first steps spend a few seconds compiling. It needs Triton (Linux and vast.ai); without it the update runs as before. Measured on Krea 2 only.
  - See [Training options](RulzTrainer-Training-options).

</details>

<details><summary>Versions 4.70 to 4.79</summary>

- **4.79.0: Base model from a Civitai or Hugging Face link.**
  - Under *Diffusion model file* (Train tab and setup Wizard) a link box takes a Civitai or Hugging Face `.safetensors` link instead of a file; *Check* shows name, size and source and pins the link to one version.
  - The file is downloaded into `models/linked/` when the run starts; on vast.ai the rental downloads it itself. Hugging Face uses your sign-in token, Civitai a new *Civitai token* box or `CIVITAI_TOKEN`; tokens never leave this PC.
  - Not yet tried with a real download or training run. See [Models and memory](RulzTrainer-Models-and-memory#a-base-model-from-a-civitai-or-hugging-face-link).
- **4.78.2: Check dataset finds every near-identical group in one press.**
  - In a set full of copies, the copies raised the match limit that should catch them, so each Check found only the closest ones and it took Check, *Move the others out*, Check again, round after round (13 rounds on a 1,115-picture set).
  - Check now plays those rounds itself and shows every group at once; a Check after the default move finds nothing more. After a move, the panel also drops the moved pictures instead of showing broken thumbnails.
  - See [Dataset tools](RulzTrainer-Dataset-tools).
- **4.78.1: Fix: Training state download set to Never was ignored.**
  - On the Fleet tab, *Automatic downloads > Training state (newest)* showed *Never* when no rule was saved, while the fleet still downloaded the newest state at the end of each vast.ai run (or every 30 minutes on interruptible rentals).
  - That default is now shown as *Automatic (by rental type)*, and choosing *Never* stops the download. If you had it on Never before, pick Never again once. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.78.0: Background thinning on Ideogram 4.6.** *Reduce the background sent through the model* (`background_kept`: half or quarter) now runs on Ideogram 4.6 text-to-image LoRAs, as on Ideogram 4 (where a quarter gave 33% faster steps with no consistent likeness change). It cannot be combined with reference pictures. Not yet measured on Ideogram 4.6. See [Training options](RulzTrainer-Training-options).
- **4.76.0: Ideogram 4.6.**
  - A new model for text-to-image LoRAs: Ideogram 4.6 dev (9.3B, the Ideogram 4 model plus a reference-picture input, Ideogram 4.6 Non-Commercial licence; accept it on Hugging Face and use a token).
  - Previews render as Ideogram's pipeline does, in 12 steps without CFG. Timestep sampling *reference* uses the noise levels of Ideogram's official 4.6 training recipe. Plain captions go to the model as written (no JSON wrap); a same-name `.json` still wins.
  - The diffusion model comes from the gated `ideogram-ai/Ideogram-4.6-dev-Comfy` (int8 ConvRot 9.59 GB by default, bf16 18.56 GB); the text encoder and VAE come from ungated repos.
  - The Wizard suggests rank 16 / alpha 16, AdamW 8-bit at 1e-4, reference timesteps and 512 + 768 px buckets for a character (Fizgig's tested preset and Ideogram's recipe). ostris' 4.6 training adapter can be used by setting *Training adapter* to its file; none by default.
  - A 4.6 file loaded as Ideogram 4, or the other way round, is refused. Edit training with reference pictures and the new UI come later; background thinning followed in 4.78.0.
  - **Not yet run on real weights or a GPU.**
- **4.75.1: Seven fixes in how the Train tab follows the model.**
  - They are in the rules the classic page and the new UI share.
  - (1) A fresh page greys out, with their notes, the nine settings the default model (MOSS-Image) cannot use; before, that happened only after a reload. No value changes.
  - (2) A page reload or a restarted Trainer no longer forgets what the model rules changed by themselves: leaving LTX-2.5 gives the model source *Single safetensors files (ComfyUI)* back, and leaving Ideogram 4 gives the turbo LoRA back, as they did without the reload.
  - **Reset** clears this as well.
  - (3) A loaded config that names its model type (`model_arch`) for a custom path keeps that model's limits and values over a reload; before, a video model's frame settings went back to 1 on every reload.
  - (4) With such a config, changing the optimizer no longer sets the frame settings to 1 and greys them out, and a turbo mode change uses that model's own sample defaults.
  - (5) Loading a config no longer runs the fine-tune switch's own rule: no fine-tune notice on a load, and after loading a prodigyplus fine-tune config, leaving prodigyplus gives the file's own learning rate back instead of 1.0.
  - (6) Notices name things as the page does: *LTX-2.5 reads Hugging Face only* (it showed an internal name), and the settings a model reset are listed by their labels.
  - (7) *Text encoder device (caching)* lists each device once (on a PC without a GPU, cpu was there twice). Known limit, not changed here: for a config that names its model type for a custom path, what the page shows or hides, and the settings file that *Start* and *Save* write, still follow the model the path names.
- **4.75.0: The new UI's Runs place works.**
  - Open it with the new **Try the new UI** button in the classic header (or http://127.0.0.1:7870/app/runs).
  - **Runs** is one list of every run on this PC and every Previous Runs record, grouped by state (running, queued, finished, stopped or failed), with filter chips, a place filter and search; you can rename and remove records there, and the queue sits in the list (move entries up and down, remove one, clear it, pause and resume).
  - Each run has its own page, live or old:
    - an **Overview** that fits one screen (the key numbers, banners, the loss and likeness charts, the race strip with *Continue from* and *Drop*, the newest pictures)
    - **Pictures** (probes and samples by step, videos and clips, a full-window viewer)
    - **Charts** (everything the classic Monitor draws, by steps or by training time)
    - **Training maps**
    - **Log** (follow, copy, download)
    - **Files** (downloads, *Copy to ComfyUI*, the four ZIPs, the likeness spreadsheet, *Make report*, *Keep newest N*)
    - and **Settings** (the run's settings, grouped).
  - **Stop** and **Kill** are on the page of the run going on this PC; a run on vast.ai is still stopped from the classic Fleet tab. A **Settings** page (gear menu) holds the notifications, what the PC does when the queue ends, the ComfyUI LoRA folder and the Previous Runs folder.
  - All of it works on a phone too. Train, Compare, Datasets and GPUs are still empty, and the classic UI at `/` works exactly as before (**Back to the classic UI** is in the gear menu).
  - [Previous runs](RulzTrainer-Previous-runs#runs-in-the-new-ui-since-4750) has more.
- **4.74.3: Saving a config asks before it replaces a file.** The wizard's *Save config* and the *Save* button beside *Config file* no longer write over a config file that is already there without asking: a dialog such as *Replace configs/my_job.yaml?* asks first every time the file exists, your own job's file included. *Cancel* leaves the file as it was; *Replace it* saves. A new file is saved at once, as before.
- **4.74.2: The wizard's Save config no longer writes over another job's config after a reload.**
  - The *Save as* box on the wizard's review follows the job name until you type your own path. After a page reload or a restarted Trainer it stopped following: renaming the job left the box on the old job's file, and *Save config* wrote the renamed job's settings over the old job's saved config without asking.
  - It follows the new name again; a path you typed yourself still stays. *Start* was never affected.
- **4.74.1: A reload or restart no longer loses the settings a loaded config set that have no box on the Train tab.**
  - After a Load (or Upload, or Open in Train tab), settings without a box of their own (LoRA dropout, the minimum bucket side, the caption extension and many more) come from the loaded config.
  - A page reload or a restarted Trainer kept every box but quietly put the defaults back for those settings, so the next Start or Save used the defaults. They now stay.
  - **Reset** now also clears them (they go back to their defaults with everything else), as its "Settings reset to their defaults" message says; before, Reset kept them.
- **4.74.0: Groundwork for the new UI's Train page, and prodigyplus keeps your values over a reload.**
  - Nothing new to click yet.
  - Under the hood, the rules for what happens when you pick a model (the settings it greys out, the sample steps and file formats it sets, the LoRA targets it switches on, the turbo modes and optimizers it allows, Alpha following Rank, the Identity preset) moved into one place, which the classic Train tab and the coming Train page of the new UI share, so the two cannot drift apart.
  - A recording of the classic tab made before the move (every model, switches back and forth, edits, reloads, loaded configs) replays exactly after it.
  - The new UI also gets its own copy of the settings on the server, kept across restarts, which its Train page will edit, and a list of every setting with its label, help text and section.
  - Fixed: with prodigyplus as the optimizer, reloading the page (or restarting the Trainer) forgot the learning rate, LoRA EMA and max grad norm you had before you picked it, so switching to another optimizer afterwards left 1.0, 0 and 0 in those boxes; your own values now come back.
- **4.73.0: Races no longer drop a configuration over noise, and a chest-up picture is no longer a headshot.**
  - A test race of two identical configurations showed that training noise alone can put them up to 7 points apart in the middle of a run, so "drop the lowest" cut one of two equal rows, and the optional seed test (`race_drop_confidence`) did too, because all probe seeds move together with that noise.
  - A new setting, *Smallest gap to drop* (`race_drop_margin`, default 7.5 points, 0 = any gap), lets the lowest leave only when its smoothed score is at least that far behind the leader's.
  - A closer round drops nobody; after 3 such rounds in a row (`race_max_close_rounds`) the lowest leaves anyway, so the race still ends; of two equal configurations one still goes then, logged as too close to call rather than as worse.
  - The seed test is now an extra check on top of the margin. The Wizard, the Train tab, the log and the race report say so. Saved configs get 7.5.
  - The prompt check's framing is stricter too: a big face counts as a headshot only with at most one face height of picture below the chin; a headshot prompt that comes back chest-up, with the chest in frame, now counts as waist-up (and as off-prompt).
  - The dataset check counts photos by the same rule. See [Training options](RulzTrainer-Training-options#probe-prompt-presets-and-the-prompt-check) and [Character LoRAs](RulzTrainer-Character-LoRAs#4-race-setups-against-each-other).
  - The 7.5 rests on two identical-row races of one recipe; with more rows a larger gap can still be noise.
- **4.72.1: Face scoring works again on a fresh install.**
  - insightface 1.0 and later (2026) also install the CPU build of onnxruntime beside the GPU build the Trainer asks for. The two share one folder, so depending on which files were written last, face scoring either did not load (a likeness run then went on with face scores n/a) or ran on the CPU only.
  - The installers (`install.bat`, and `install.sh`, which vast.ai's setup runs) now remove the CPU build after the requirements and put the GPU build back whole. Running the installer again repairs an existing install: update the Trainer in the launcher, or provision a vast.ai instance again.
  - The repair first checks that the GPU build can be downloaded, and changes nothing when it cannot. A run with face references that scores its pictures now refuses to start, before the model loads, when face scoring cannot load, and the message says how to fix it (run the installer again, or clear the face references).
  - See [Troubleshooting](RulzTrainer-Troubleshooting). Checked with insightface 2.1 and onnxruntime-gpu 1.32.0 on Windows (pip) and Linux (uv); not yet on a rented instance.
- **4.72.0: A first look at the new UI.**
  - The Trainer now also serves a new web UI at `/app/` (for example http://127.0.0.1:7870/app/), beside the classic one at `/`, which works exactly as before.
  - So far the new UI has only its frame: a top bar with the five places it will grow into (Train, Runs, Compare, Datasets, GPUs, all still empty), a run pill that follows the current run live (step, time left, setup progress, queued runs; click it for Runs), the free disk space, the vast.ai credit while something is billing, and the light/dark switch, which it shares with the classic UI.
  - It fits any window width and works on a phone, where the places move to a bottom bar. If the Trainer restarts, the page reconnects by itself.
  - The new UI answers only to `localhost`, IP addresses, this PC's short name and, when started with `--tailscale`, its Tailscale name; if you reach the Trainer through any other name (a reverse proxy, say), add that name to the environment variable `RULZ_ALLOWED_HOSTS` (comma-separated).
  - Everything you do still happens in the classic UI: the new places fill in over the next releases. On vast.ai, a fresh install now downloads only the newest version of the code, which is quicker.
- **4.71.3: Anima loads from the Hugging Face cache on Linux.**
  - On a rented Linux machine, Anima training stopped before its first step with "... is not a .safetensors file": the Hugging Face cache stores the model under a hash name and links `anima-base-v1.0.safetensors` to it, and the Trainer checked the hash name instead of the name it was given.
  - It now checks the name it was given. A full Anima training run on a GPU has not been done yet.
- **4.71.2: Background thinning measured on ten more models.**
  - The text of *Reduce the background sent through the model* (`background_kept`) in the WebUI and the README said it was measured on Krea 2 only.
  - A test on a rented RTX PRO 6000 (1 MP, 300 steps, the same pictures, optimizer, learning rate and schedule for every model, a quarter of the background against all of it) gave faster steps on MOSS-Image (36%), FLUX.2 Klein 9B and 4B (34%), Z-Image, FIBO 2.0 and Ideogram 4 (33%), FLUX 3 Klein (32%), Qwen-Image 2.1 (30%), and MiniMax-H3-Image and P-H3-Image (21%, since one of their tokens covers 2x2 cells and the ring around the person is wider).
  - Peak memory stayed the same, nothing recompiled, and likeness showed no consistent change (one 300-step run per setting: higher with a quarter on six models, lower on three, each difference under 1.5 standard errors of the probe seeds' spread).
  - The text now says so. Anima did not run in the test and stays unmeasured.
- **4.71.1:** **Another tool's template is no longer listed as the trainer's** (Rent GPUs, the send dialog). A vast.ai template or instance counts as a RulZ AI Trainer one when its setup script is a `provision.sh` with "rulz" in its address.
  - The name of the GitHub account holding the script counted too, so an account with "rulz" in its name had every `provision.sh` it keeps taken for the trainer's, for example a gist that installs another trainer: such templates were listed under Rent (never as the default) and a running instance rented from one could be picked for a send.
  - The account's name is now left out; the repository, branch and file decide, and a template with the trainer's own `RULZ_` settings is recognised as before.
- **4.71.0:** **Background thinning for MiniMax-H3-Image and P-H3-Image** (`background_kept`: half or quarter; on these two models not yet run on a GPU). *Reduce the background sent through the model* now also runs on the two H3 image models.
  - One of their tokens covers 2x2 latent cells (32 px), so the choice is made per token: a token runs when any of its cells is the person or the face box, the ring around the person is 2 tokens (64 px), the share of the background is counted in tokens, and the loss reads the 4 cells of each kept token.
  - On P-H3-Image the 4 silent-audio rows always run. The speed-up and the likeness under thinning are not measured on these two models. MiniMax-H3 video, SDXL and the other video models stay out.
  - See [Training options](RulzTrainer-Training-options).
- **4.70.1: vast.ai templates with the image and its tag in separate fields.**
  - `scripts/vast/create_template.sh` gave vast.ai's CLI the image and its tag as one (`vastai/pytorch:cuda-12.8.1-auto`), and the template then held the tag twice, in the image and in the tag field.
  - It now writes them apart, as vast.ai's web editor does. For a template made by the old script, RulZ AI Trainer no longer sends an image name with two tags in its offer search (vast.ai's search answered the same either way in a test, so nothing was traced to this).
  - A template made with the fixed script was compared with a working one on vast.ai; no instance was rented from it.
- **4.70.0:** **Background thinning for nine more models** (`background_kept`: half or quarter; on the new models not yet run on a GPU). *Reduce the background sent through the model* ran on Krea 2 only.
  - It now also runs on MOSS-Image, FIBO 2.0 (text-to-image LoRAs), Qwen-Image 2.1, FLUX 3 Klein, FLUX.2 Klein 9B and 4B, Ideogram 4, Z-Image and Anima. Measured on Krea 2 (RTX PRO 6000, 1 MP, 300 steps): half gave 25% and a quarter 35% faster steps than all, with the same likeness and the same peak memory.
  - On the nine new models the speed-up and the likeness under thinning are not measured yet; expect a smaller gain on FLUX.2 Klein, where the text rows are a large part of each step.
  - The trainer also checks the setting again once it has found the model's family, so a model folder whose name gives no family is refused at the start instead of failing at the first step.
  - MiniMax-H3-Image and P-H3-Image followed in 4.71.0; SDXL and the video models stay out. See [Training options](RulzTrainer-Training-options).

</details>

<details><summary>Versions 4.60 to 4.69</summary>

- **4.69.2:** **vast.ai: the WebUI keeps its port over a restart, and a new instance installs quicker** (from an audit of the template; tried with the real WebUI and in ordinary Python environments, not yet on a real instance).
  - Restarted while a browser tab or the Instance Portal was connected (an update before a send, the Fleet's *Update*, `sync --restart-webui`), the WebUI used to find its own port "busy" for about a minute and come back on the next one, which the portal does not serve: the portal's loading page then stayed for good.
  - It now takes its port back at once, and on an instance it starts with the new `--strict-port`: that port or an error in the service's log, never another port.
  - On first boot only the trainer's branch is downloaded (14 MB, before 168 MB with every other app of the suite), the requirements are installed with `uv` where the image has it (19 s against 46 s for the same packages in a test; pip does whatever uv cannot, `RULZ_NO_UV=1` uses pip alone), a folder that already holds files no longer stops the install, and the provisioning log says how long each step took.
  - See [Troubleshooting](RulzTrainer-Troubleshooting#the-webui-on-a-vastai-instance-does-not-load-or-takes-long-4692).
- **4.69.1:** **The Fleet uploads a run's own files, after you confirm them** (not yet run against a real instance).
  - A sampling, turbo or merge LoRA, a model file, reference pictures or the regularisation folder that a run's settings name on this computer (from the Train tab, a config file or a change typed under Changes) used to go to the instance as written, so the run failed there with `FileNotFoundError`.
  - Now **Add to the fleet queue** lists each such file and folder with its size first; on **Upload and queue** they go to the instance's `models/sent/` before the run starts (a file it already has is not sent again) and the run reads them there.
  - A file changed since you queued the run is refused. A past run's settings are written by the instance, so they never upload files of this computer: a drive path in them is refused (pick the file on the Train tab, or type it under Changes), and nothing they name is looked up here.
  - Network paths are refused without being looked up, and a drive or the home folder is never uploaded. On the command line `queue add` and checkrun need `--upload-local-files` and print the list.
  - Send to vast.ai and the Fleet now also send Wan 2.2 A14B's low-noise expert file and the sample clips' start, end and reference pictures. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.69.0:** **OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr** (`network_type: oftlokr`, `loralokr`, `oftloralokr`; not yet run on real weights). Three more combined adapters next to OFT + LoRA: each trains its parts together on the same layers and saves one file.
  - An OFT part rotates the layer's own output; a LoRA part and a LoKr part add their change on top, unrotated; the LoKr part always runs at scale 1.
  - Each kind uses its parts' own settings (OFT block size and constraint, LoRA rank and alpha, LoKr factor), and a new **LoKr lr ratio** (`combined_lokr_lr_ratio`) sets the LoKr part's learning rate next to the existing rotation ratio.
  - Races can put LoRA, LoKr, OFT and all four combined kinds side by side.
  - The files use new key prefixes (`rz2_oft.`, `rz2_lora.`, `rz2_lokr.`) and load in ComfyUI only through the **RulZ OFT + LoRA + LoKr Loader** node from ComfyUI-RulZnodes 1.18.0 or later (the renamed RulZ OFT + LoRA Loader), which has a strength for each part; the 1.17.0 node refuses them instead of loading part of one.
  - OFT + LoRA files are unchanged. Checked on CPU: the node gives the trainer's own result to within about 5e-7 for all four kinds. See [Training options](RulzTrainer-Training-options#adapter) and [ComfyUI](RulzTrainer-ComfyUI).
- **4.68.1:** **LoKr merges exactly as ComfyUI, ambiguous norm names refused** (Merge LoRAs into the model; not yet run on real weights).
  - A LoKr file merged into the model now gives the same weights ComfyUI loads in every case: before, LoKr files on a video model's 3-D convolutions (or 1-D ones) with a full second factor came out different, and a 1x1 conv-shaped LoKr on a Linear layer was skipped.
  - In a kohya-named file, a norm offset whose name a norm shares with another layer is now refused instead of landing on that layer.
- **4.68.0:** **Merge LoRAs into the model before training** (`merge_loras`; not yet run on real weights).
  - The Train tab's Model section has a new list, **Merge LoRAs into the model**: each LoRA in it is added to the model's own weights as the model loads, before it is quantized, in list order, each at its own strength (Wan 2.2 A14B rows also pick an expert).
  - It is on for training, samples and probes, on this PC and on vast.ai (Send uploads the files), for every model family. The saved LoRA holds only the new training; its metadata and model card name the merged LoRAs, so load those first in ComfyUI at the same strengths.
  - A LoRA that fits no layer of the model is refused (a partial fit warns), as are OFT, BOFT, OFT + LoRA, GLoRA and Tucker-decomposed files, and resuming with a different merge.
  - See [Training options](RulzTrainer-Training-options#merge-loras-into-the-model-4680).
- **4.67.0: Delete a dataset.**
  - An opened dataset that lives in `datasets/` has a red **Delete dataset** button next to *Remove from list*. A confirmation shows its images, captions and size first.
  - On Windows the folder goes to the Recycle Bin (Windows still deletes it for good when it is bigger than the Recycle Bin's size limit, or on a network drive); Linux, Docker and vast.ai have no Recycle Bin, so there it is deleted for good, and the confirmation says so.
  - It is refused while a run going, a queued run, a Fleet run or a Send still reads the dataset, or while a copy into it is under way. Folders added from elsewhere keep only *Remove from list*, and Hugging Face zip datasets keep *Forget*.
  - See [Dataset tools](RulzTrainer-Dataset-tools).
- **4.66.0: Favorite or ignore a machine from the Fleet tab.**
  - Each instance card's **⋮** menu has **Favorite this machine…** and **Ignore this machine…**: the vast.ai machine the instance runs on goes on the shared list of favorite and ignored machines (the Rent GPUs tab's, read by every RulZ app that rents on vast.ai), and the same item takes it off again.
  - The instance keeps running, billing and taking queued runs; the card's title shows **Favorite machine** or **Machine ignored**. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.65.1: A model switch resets the LoRA's layers.**
  - Picking a model of another family on the Train tab now ticks that model's default **Target layers**, trains every block again and empties a video model's photo layers and blocks.
  - Before, ticks you had changed stayed, so a switch from MiniMax H3 to Krea 2 kept H3's ticks (and missed Krea 2's `attn_gate` and `text_fusion`). A message names what was reset; variants of one model (Krea-2-Raw and Krea-2-Turbo) keep your ticks.
  - See [Training options](RulzTrainer-Training-options).
- **4.65.0:** **OFT + LoRA** (`network_type: oftlora`; not yet run on real weights). A new adapter that trains an OFT rotation and a LoRA together on the same layers: the rotation turns the layer's own output, and the LoRA adds its change on top, unrotated.
  - It uses OFT's block size, constraint and scaled learning rate, the LoRA's rank, alpha and LoRA+, and a new `oftlora_oft_lr_ratio` for the rotation's learning rate. Races can put LoRA, OFT and OFT + LoRA side by side.
  - The file holds both halves, so it loads in ComfyUI only through the **RulZ OFT + LoRA Loader** node from ComfyUI-RulZnodes 1.17.0 or later, which has a strength for each half; stock LoRA loaders load nothing from it.
  - Checked on CPU: the node gives the trainer's own result to within about 5e-7.
  - Also a Test LoRAs fix: a DoRA LoRA tested after an OFT, BOFT or OFT + LoRA file no longer fails. See [Training options](RulzTrainer-Training-options#adapter) and [ComfyUI](RulzTrainer-ComfyUI).
- **4.64.0:** **Krea 2 background thinning** (`background_kept`: all, half or quarter; Fizgig's *Reduce the background sent through the model*; first measured on a GPU on 2026-12-06, see 4.70.0).
  - With the region-weighted loss on, each step on a picture with a person mask sends only the person, a 2-cell ring and half or a quarter of the rest of the background through the model; Fizgig measured 24-30% faster steps at 1 MP with a quarter.
  - Samples and probes always use the whole picture. Krea 2 only until 4.70.0; batch 1; refused with Isolation (which the Wizard picks for character runs with a trigger word), races, data parallel and a few loss features.
  - Windows plans 1 GB more. See [Training options](RulzTrainer-Training-options).
- **4.63.0: Three more items from Fizgig.**
  - (1) **Prodigy + Schedule-Free** (`optimizer: prodigyplus`; not yet run on a real model): finds its own learning rate (the Learning rate box is locked to 1.0) and averages the weights instead of following a schedule; saves, samples and probes use the averaged weights.
  - Options go in `prodigyplus_args`, default `d0=1e-5 use_orthograd=True eps=None` (bias correction is left out: Fizgig found it held the rate at its start for a whole Krea 2 run).
  - The weight average, gradient clipping, races, a full fine-tune and a few other settings are refused with it. The Wizard does not pick it.
  - (2) **A missing Turbo LoRA file stops Start**: a `turbo_lora` or `turbo_lora_2` file of your own that is no longer on disk is named on Start and in Check settings, instead of failing after the model loaded; a Send to vast.ai now also uploads `turbo_lora_2` (Wan 2.2 A14B's second Lightning file).
  - (3) A README tip for ostris's smoother **H3 Image VAE** (a decoder-only fine-tune, so it works with any H3 Image LoRA). See [Training options](RulzTrainer-Training-options).
- **4.62.2: Steadier download status on instances.**
  - When the PC has an instance download a file itself (from Hugging Face or a bucket), the download and its status check no longer trip over each other when they touch the status file at the same moment.
  - On Windows that collision could show a download that was going fine as "none", "failed" or "interrupted". A download that finished just as its status was checked is now reported done instead of interrupted; this could also happen on Linux instances, where the PC already recovered by asking again.
  - Fixes an occasional test failure; downloads work as before.
  - Also text fixes from the wiki audit: the WebUI's FIBO 2.0 help says ComfyUI runs FIBO 2.0 but its LoRA loader does not map these LoRAs (use them in diffusers), and the README's SDXL list allows compile_model and hra, refuses keel3_fb, and its Settings a model cannot use section names the LTX and Wan 2.2 A14B rules, all seven video models and transformers 5.14.1+.
- **4.62.1: The Wizard's Rank, Alpha and DoRA settings for LoHa, GLoRA and DeLoRA.**
  - The Wizard's Rank setting now shows for every adapter with a rank (LoRA, LoHa, GLoRA, DeLoRA, PSOFT, HRA), Alpha for those with an alpha (DeLoRA has lambda instead, PSOFT and HRA none), and the DoRA switch for LoRA, LoKr, LoHa and GLoRA; before, Rank and Alpha showed only for plain LoRA and DoRA only for LoRA and LoKr.
  - The Test LoRAs tab refuses a seed soup under a config with DoRA before it starts, instead of stopping partway, and LoHa files can be souped there.
- **4.62.0:** **BOFT adapter** (`network_type: boft`; not yet tested on real weights): butterfly OFT, OFT in several stages (*Butterfly stages*, `boft_stages`, 2) that together mix output channels one OFT layer cannot reach.
  - It reuses the OFT block size, constraint and scaled lr, and each stage costs about one OFT's step time and memory. Files load in ComfyUI's normal LoRA loader exactly as trained (checked on CPU against ComfyUI's own code).
  - OFT is the one confirmed gain on Krea 2 and BOFT is its closest relative, so it is worth a race row. See [Training options](RulzTrainer-Training-options).
- **4.61.0: Three items from Fizgig 9.9.**
  - (1) The Wizard's **Style** goal now trains on **CAME at a fixed 5e-5** on MOSS-Image, Anima, Qwen-Image 2.1, FLUX 3 Klein, Krea 2, Z-Image Turbo, SDXL, MiniMax H3 Image and MiniMax H3, after Fizgig's Style presets (on an 8-picture papercut set CAME learned the style where Muon at the same rate did not, and brought people into the style where Automagic v3 left them nearly photographic); Z-Image Base gets Muon at 1.5e-4; other models keep their picks.
  - Fizgig compared CAME with Muon and Automagic v3, not with AdamW8bit, and CAME has not run on a real model here yet.
  - (2) **Weight average in system memory** (`ema_on_cpu`: auto, on or off): the LoRA's averaged copy can live in system memory, averaged on a background thread with the same numbers.
  - Auto does it from 256 MiB (a LoKr factor 8 on Krea 2 is about 0.8 GB), or from 32 MiB when blocks are swapped; a rank-16 LoRA stays on the card. Not yet run on a GPU.
  - (3) **A new dataset clears the last run's subject settings**: on the Train tab, ticking a dataset that replaces the last one resets the regularisation folder, LoRA Isolation and the face and body references outside the new folder, with a note.
  - See [Training options](RulzTrainer-Training-options).
- **4.60.0:** **HRA adapter** (`network_type: hra`; Householder reflection adaptation, ported from Hugging Face PEFT): a rotation-type adapter like OFT that trains `lora_rank` reflection vectors per layer (an even rank) and starts exactly at the base model, with about half a LoRA's weights at the same rank.
  - Its saved file is a plain LoRA holding HRA's exact weight change, so it loads in ComfyUI, diffusers and other LoRA loaders with no new code, and SDXL and Anima accept it.
  - An HRA run resumes only from its training state folder (which also holds `adapter_native.safetensors`), not from the LoRA file. DoRA, dropout, an odd rank, Hull and a full fine-tune are refused.
  - Not yet run on real weights. See [Training options](RulzTrainer-Training-options).

</details>

<details><summary>Versions 4.50 to 4.59</summary>

- **4.59.0:** **Intruder reduction** (experimental; ported from PEFT's `reduce_intruder_dimension`, Apache-2.0).
  - A post-hoc tool for a finished LoRA: in each layer it finds the new directions the LoRA added that the base model has nothing like ("intruder dimensions", tied to forgetting in the paper behind it) and turns them down to 0.75 (or another lambda).
  - It saves a new LoRA next to the original, in the same layout, and never overwrites a file. PEFT warns this costs some task accuracy, so compare 0.75 and 0.5 with the original in Test LoRAs.
  - Runs on the CPU unless you pick a GPU. Refuses DoRA, LoKr, OFT and other non-LoRA files. Not yet tested on real weights. See [Previous runs](RulzTrainer-Previous-runs#intruder-reduction-since-4590).
- **4.58.0:** **PSOFT adapter** (experimental, after PEFT; never run on real weights). `network_type: psoft` finds each layer's top singular directions once at the start and trains only a small rotation of them, plus two scale vectors.
  - The start takes an SVD of every targeted layer, and its time is logged: roughly 2 to 15 minutes on a CPU for a 12B model at rank 32; on a GPU it should be far faster, not yet measured.
  - The saved file is an exact plain LoRA of the same rank, so ComfyUI, diffusers and kohya-style tools load it; a PSOFT run resumes only from its state folder (`adapter_native.safetensors`).
  - PSOFT is an orthogonal method like OFT, the one adapter with a confirmed gain on Krea 2, but it only rotates each layer's top directions, which may be too narrow to learn a new face.
  - Not with DoRA, LoRA+, a fine-tune, Keel's face gain, Hull or races (run it as its own job). See [Training options](RulzTrainer-Training-options#adapter).
- **4.54.0:** **EVA LoRA start** (`lora_init: eva`, after PEFT's EVA, Explained Variance Adaptation).
  - Before step 1 a short pass over the training pictures (at most `eva_batches` forwards with no gradient) finds the directions each LoRA layer's input varies in most, and `lora_down` starts as those; `lora_up` stays zero, so step 0 is the base model and the base weights are never changed.
  - `eva_rho` above 1 (default 2) shares the total rank out between the layers by how much each explains, so the ranks differ per layer; the files load in ComfyUI as usual. The pass leaves the training batches and noise as they would be, and the log gives its time and extra memory.
  - Opt-in, LoRA only (DoRA works), skipped on resume; in a race, EVA rows need `eva_rho: 1`. The evidence for EVA is from language models; not yet tested on real weights, so race it against the default start.
  - See [Training options](RulzTrainer-Training-options#adapter).
- **4.53.0:** **DeLoRA adapter** (experimental, after PEFT). `network_type: delora` trains a LoRA's direction and its size apart: one number per layer, `delora_lambda` (default 15), caps how big the change can get.
  - The saved file is a plain LoRA, so ComfyUI and diffusers load it as usual; a DeLoRA run resumes only from its state folder (its `adapter_native.safetensors`). Start at a learning rate 10 to 100 times a LoRA's (PEFT used 1e-3).
  - The change is lambda-sized from the first steps, so lower lambda for a smaller change. In PEFT's own FLUX.2 Klein test DeLoRA scored lower than a LoRA and changed unrelated prompts more; not yet tested on real weights here.
  - See [Training options](RulzTrainer-Training-options#adapter).
- **4.52.0: LoHa and GLoRA adapters (opt-in, never run on real weights).**
  - Two more LyCORIS adapter kinds, `network_type: loha` and `glora`, added as completeness options; LoKr and DoRA tied a plain LoRA on Krea 2, so expect no gain. LoHa multiplies two rank-r pairs element by element; GLoRA adds a change that scales with the layer's own weight plus a low-rank part.
  - Both use rank and alpha and work with DoRA, quantized bases, resume, races, EMA, weight noise and the Lora Tester. Their files load in ComfyUI (small files checked against ComfyUI's own adapter code).
  - A GLoRA rank must stay below the smaller side of every layer it trains, and GLoRA files cannot be souped or used as sampling LoRAs. See [Training options](RulzTrainer-Training-options).

</details>

<details><summary>Versions 4.40 to 4.49</summary>

- **4.46.0:** **Warning when steps get slower** (after Fizgig). The training log, a Monitor banner and an optional "A run on this PC is getting slower" notification say when steps slow to 1.6x, and again 3x, their fastest so far (time per step divided by the latent size trained, median of the last 10 steps).
  - The first 5 steps, compiling steps and races are left out; each resolution step-up stage starts afresh. The message names the usual causes (Windows spilling into system memory, short memory, heat, other programs) and fixes.
  - See [Troubleshooting](RulzTrainer-Troubleshooting).
- **4.45.0:** **Anima** (CircleStone Labs; after Fizgig): LoRA training on Anima Base, previews on Anima Turbo (10 steps, no guidance), and the community's 40-block Anima 2.9B as its own preset.
  - LoRA files are kohya format and load in ComfyUI. The Wizard card is marked **Non-commercial** (CircleStone Labs Non-Commercial License): Character and object use rank 16 with Muon at 1e-4 for about 50 epochs; Style uses AdamW8bit at 5e-5 (Fizgig's Style preset uses CAME 5e-5, which the Wizard does not pick).
  - Full fine-tune, LoKr, OFT, DoRA and fp8 model files are refused, and a 2.9B LoRA is refused on the 28-block model. Not yet run on the real model. See [Models and memory](RulzTrainer-Models-and-memory).
- **4.44.0:** **Regularisation fallback caption and per-prompt sample seeds** (after Fizgig). `reg_caption` gives one caption (e.g. "a woman") to regularisation pictures that have none, instead of stopping the run.
  - A sample prompt ending in `--seed 77` (or `--d 77`) renders on seed 77 at every sample point, so a prompt with and without the trigger word can share a seed; other prompts keep their seeds.
  - Unit-tested only. See [Training options](RulzTrainer-Training-options).
- **4.42.0:** **LoRA Isolation side-by-sides as diptychs, with stranger masks** (after Fizgig).
  - Side-by-side captions now end "a split-screen diptych of two separate close-up portraits", and the stranger's own background no longer trains: their half of each picture counts only where the stranger is (a person mask from the strangers set), while your subject's half trains whole.
  - On for every Isolation run; the strangers set downloads again once, and existing side-by-sides rebuild at the next start. Not yet run on a real model here. See [Dataset tools](RulzTrainer-Dataset-tools).

</details>

<details><summary>Versions 4.30 to 4.39</summary>

- **4.39.0: Speed boost in H3 Image samples.** An opt-in switch (`sample_speed_boost`, off by default) renders the first steps of MiniMax-H3-Image training samples at half width and height, then grows them to full size, for faster previews. Likeness probes, self-training pictures and LoRA tests always stay full size. Not yet timed or compared on the real model. See [Training options](RulzTrainer-Training-options).
- **4.38.1: Test fix only.** The LTX-2.3 log-mel check keeps its strict tolerance on normal-volume parts of a clip and allows a little more in near-silent parts, where CPU rounding differences are magnified. No change to the trainer itself.
- **4.38.0: CAME optimizer.** `came` is a new optimizer choice for LoRA, LoKr and OFT runs: Adafactor's small state with a confidence-scaled step. Its steps run larger than AdamW's at the same rate, so start near 5e-5 (the log warns above 1e-4); a full fine-tune refuses it. The Wizard does not pick it yet. Never run on a real model here. See [Training options](RulzTrainer-Training-options).
- **4.36.0: .7z datasets from Hugging Face.** *Add from Hugging Face zip* also takes a link to a `.7z` (plain or AES-256, with or without encrypted file names), on this computer and on a vast.ai instance, under the same safety checks as a zip. See [Dataset tools](RulzTrainer-Dataset-tools#datasets-from-a-hugging-face-zip-4350).
- **4.35.0: Datasets from password-protected zips on Hugging Face.** *Add from Hugging Face zip* takes a link and a password per zip (one dataset per zip, several at once). *Send to vast.ai* has the instance download and unpack the zip itself instead of uploading the folder from your computer, and skips a zip it already has. See [Dataset tools](RulzTrainer-Dataset-tools#datasets-from-a-hugging-face-zip-4350).
- **4.34.0: Favorite and ignored vast.ai machines.** Star a machine on the Rent GPUs tab to list it first, or ignore it to hide it from every later search. The lists are shared with the other RulZ apps that rent on vast.ai.
- **4.33.1: Readable dataset table.** Each dataset row is now two lines: the tick and the folder, then its boxes (resolutions, repeats, loss weight, per epoch, trigger, class, kind, probe prompts) at a readable width. In a narrow window or on a phone the boxes wrap onto more lines instead of being squeezed to a few letters.
- **4.33.0: Faster FP4 backward, int8 backward by default, MiniMax H3 samples from pictures.**
  - With `nvfp4_backward: fp4`, the transposed weight is now re-quantized by one fused kernel with the same results: on an RTX 5090 a Krea 2 step at 1 MP went from 1.193 to 1.045 s (-12%).
  - `int8_backward` now defaults to `int8` (13-18% faster): a 9-run likeness race on Krea 2 saw no loss from it (configs that set the key keep it). MiniMax H3 clip samples can start from a first and a last picture (FL2VA base) or use up to two reference pictures (Ref2VA base).
  - See [Models and memory](RulzTrainer-Models-and-memory#speed) and [Training options](RulzTrainer-Training-options#adapter).
- **4.32.0: Element boost, INT8 attention for H3 Image previews, Keep newest N.**
  - **Element boost** (opt-in, after Fizgig) weights the face and hair 9x in 3-on / 1-off stretches for the first 12 epochs or 600 batches, only on buckets of at least 0.75 MP.
  - **INT8 attention in samples** (opt-in) makes MiniMax-H3-Image samples and probes use the same INT8 attention as ComfyUI, so previews match ComfyUI's renders more closely (needs `pip install comfy-kitchen`).
  - **Keep newest N...** on the Previous Runs tab moves a finished run's older step checkpoints into a `_trimmed_<time>` folder (nothing is deleted). The Wizard recommends lr 5e-5 with Adafactor for MiniMax-H3-Image fine-tunes.
  - None of the three new features has run on a GPU yet. See [Training options](RulzTrainer-Training-options#element-boost-4320) and [Previous runs](RulzTrainer-Previous-runs#keep-newest-n-for-a-finished-run-4320).
- **4.31.0: Model cards for publishing a LoRA.**
  - **Model card** on the Previous Runs tab writes a Hugging Face `README.md`, Civitai's form fields, a copy of the LoRA with a cleaned header and the sample images you tick into the run's `card/` folder, and can upload them to a Hugging Face repo after a confirm that shows whether the repo is public.
  - Local paths, your user name, dataset folder names, e-mails, tokens and (unless you allow it) the job name are kept out. Not yet tried with a real upload. See [Previous runs](RulzTrainer-Previous-runs#model-card-since-v4310).
- **4.30.1: An empty number box no longer stops the start.** A box left empty failed **Start** with "float() argument must be a string or a real number, not 'NoneType'". It now takes that setting's default, and a warning names each box that did.
- **4.30.0: Preset probe prompts name each person, and Keel with Isolation (opt-in).**
  - In a multi-person LoRA Isolation run a probe preset's "the character" now becomes each person's joined trigger, instead of stopping the run at start; the presets' subject stays "a person" when the people's classes differ.
  - New **Keep Automagic / Keel** switch (`isolation_keep_optimizer`, experimental, off by default): an Automagic or Keel pick trains as picked under Isolation, within its own min and max lr, instead of AdamW.
  - Not yet tried in a real run. See [Dataset tools](RulzTrainer-Dataset-tools#lora-isolation).

</details>

<details><summary>Versions 4.20 to 4.29</summary>

- **4.29.0: Keel and Automagic 4 keep one sensitivity reference per Wan 2.2 A14B expert.**
  - The reference that caps each weight's step was shared by the whole optimizer, so with A14B's two experts one expert's steps overwrote the other's. Now each expert measures and keeps its own, the waiting expert's stays untouched, and each expert's first step only measures.
  - A run saved by 4.27.0 resumes with a reference per expert. Every other model, and an A14B run that trains one expert, trains exactly as before. The review warning about Keel on A14B is gone; adamw8bit stays the recommendation (ai-toolkit's choice).
  - The effect on likeness is unmeasured.
- **4.28.0: One likeness check per person in LoRA Isolation runs.**
  - With two or more people and likeness probes on, each person gets their own references (the ticked photos, split by dataset folder), probe prompts, 0-100 scale, graph line and `<job>_best_<person>.safetensors`; the run's best, early stop and lr control follow the weakest person; a bleed table shows how much each person's test pictures look like the others.
  - `likeness_per_person: off` keeps the old single check. Some features are not available in this mode yet. Not yet tried in a real training run. See [Dataset tools](RulzTrainer-Dataset-tools#one-likeness-check-per-person-4280).
- **4.27.0:** **Wan 2.2 A14B LoRAs, text-to-video and image-to-video** (experimental).
  - Pick **Wan 2.2 T2V-A14B** or **Wan 2.2 I2V-A14B**: two 14B experts (high-noise for the early steps, low-noise for the rest), trained in one run with a LoRA each, saved as `<name>_high_noise.safetensors` + `<name>_low_noise.safetensors` for ComfyUI's Wan 2.2 workflows.
  - The experts alternate every 10 steps and only one is on the GPU at a time. I2V uses each clip's first frame as its start picture. Samples use the Lightning LoRA pair (4 steps).
  - Every place that reads LoRA files (pruning, best saves, resume, Previous Runs, Copy to ComfyUI, Fleet) treats a pair as one checkpoint. Not yet run on the real models or loaded in ComfyUI; the memory numbers are estimates.
  - See [Training options](RulzTrainer-Training-options#wan-22-a14b-4270).
- **4.26.0:** **LTX-2.3 and LTX-2.5 text-to-video LoRAs with sound** (experimental). Pick the **LTX-2.3** preset (single files from Lightricks/LTX-2.3, Gemma 3 12B from Comfy-Org) or **LTX-2.5** (only the gated diffusers repo Lightricks/LTX-2.5-Diffusers; accept its licence and run `hf auth login` first).
  - Clips with a sound track train voice and sound with the video (**Audio loss weight**, default 1.0); pictures and silent clips train video only. Samples use Lightricks' distilled LoRA (8 steps); clip samples are saved as MP4 with sound and play in the **Samples** tab.
  - Saved LoRAs carry their licence in the metadata. Not yet run on the real models or loaded in ComfyUI; the memory numbers are estimates. See [Training options](RulzTrainer-Training-options#ltx-23-and-ltx-25-4260).
- **4.25.1: Fixes.** The wizard no longer crashes ("'bool' object has no attribute 'strip'") when **Compile the model** is set to on or off. A send to vast.ai that is refused now shows its reason (for example a run of that name already being sent) instead of only "The send could not be made."
- **4.25.0:** **Wan 2.2 TI2V-5B text-to-video LoRAs** (experimental). Pick the **Wan 2.2 TI2V-5B** preset: pictures train as one-frame videos and clips at 24 frames per second; samples are clips or stills; the LoRA is saved in ComfyUI's format.
  - Files come from Comfy-Org's Wan 2.2 repack or the diffusers repo; the VAE and latent cache are shared with PAN 2.
  - **Also changed:** Keel's face gain and Hull's region gains did nothing on PAN 2 before and now act on its video-stream layers, so PAN 2 runs that use them train differently; a PAN 2 clip after a still no longer crashes with attention maps on.
  - Not yet run on the real model or loaded in ComfyUI; the memory numbers are estimates. See [Training options](RulzTrainer-Training-options#wan-22-ti2v-5b-4250).
- **4.24.0: Control the self-tuned learning rate.**
  - For Automagic and Keel: **Reset lr at Max lr** drops the rate back to a value you choose each time it reaches Max lr; Keel's lookahead can pull to a set rate (**Pull to lr**) and keep it as the new ceiling (**Pull lowers Max lr**), for a start-high, finish-low run.
  - Min lr, Start lr, Max lr and Reset to now sit in one row. Not yet measured on a real run. See [Training options](RulzTrainer-Training-options#controlling-the-self-tuned-rate-4240).
- **4.22.0: Edit training for FIBO 2.0.** Set **Control folder** on a dataset row and each picture trains with its before-the-edit control picture, the caption being the edit instruction. Samples render the first pairs; the Dataset tab counts the pairs. Not yet tested on the real model. See [Training options](RulzTrainer-Training-options#edit-training-with-fibo-20-4220).
- **4.21.0: Resume points off the instance.**
  - The newest training state of a vast.ai run is downloaded to this PC (during the run on interruptible rentals), and a **Continue** button on Fleet and Previous Runs carries the run on here, on another instance or on the same one.
  - An interrupted run on an interruptible rental is continued on its own. Training states load with PyTorch's safe loader, and a resume onto a different model, rank or target groups is refused.
  - See [Cloud and remote](RulzTrainer-Cloud-and-remote#resume-points-off-the-instance-4210).
- **4.20.0: What your vast.ai rentals cost.** A Spend card on the Rent GPUs tab shows billed and estimated spend for today, 7 and 30 days, per instance and per run, with idle time and stopped disks named, and alerts when a daily budget is passed or the credit runs low. See [Cloud and remote](RulzTrainer-Cloud-and-remote#spend-4200).

</details>

<details><summary>Versions 4.10 to 4.19</summary>

- **4.19.0: Style and object goals in the Wizard.** The first page asks whether you train a character / person, a style or an object (animal, product, thing), and the pages, recommendations, sample prompts and dataset kind follow it. Style and object runs have no likeness score: you pick the best checkpoint by eye from the samples, Test LoRAs or Blind compare. See [Getting started](RulzTrainer-Getting-started).
- **4.18.0: Check dataset.** The Dataset page checks a dataset before training, on the CPU: near-identical photos (pick one to keep and move the others out), faces (none, several, too small, cut off; size and head-turn spread), the headshot / waist-up / full-body mix, and photos that would be upscaled. Its warnings also show before a run starts. See [Dataset tools](RulzTrainer-Dataset-tools#check-dataset-since-v4180).
- **4.17.0: Blind compare.** Previous Runs and Test LoRAs show two runs' (or two steps', or two test columns') images of the same prompt and seed side by side as X and Y, shuffled and unnamed, and keep your votes. **Your votes** shows wins per run and how often each automatic score agrees with you. See [Previous runs](RulzTrainer-Previous-runs#blind-compare-since-v4170).
- **4.16.0: Experiments.**
  - Queue again can run ticked runs again with several seeds as a named experiment, each ticked run an arm.
  - The new **Experiments** section on Previous Runs scores each finished run once and shows each arm's mean, spread and 95% interval, a plain verdict against a baseline arm (settled, or how many more runs would likely settle it), and every earlier run with the same settings.
  - See [Previous runs](RulzTrainer-Previous-runs#experiments-since-v4160).
- **4.15.1: Safer downloads from vast.ai.**
  - File names a rented instance sends (download lists and archives, remote-render pictures, LoRA test images) must now be plain Windows file names: no `:` (which would write a hidden stream into a file such as `status.json`), no device names such as `CON`, `NUL` or `COM1` (with any extension), no trailing dot or space, no control characters.
  - A download also unpacks only the files the instance listed, with no symlinks. A list that breaks these rules is refused before anything is written, and a destroy then stops the instance instead.
  - See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **4.15.0: Notifications and after-queue actions.**
  - Get a message on ntfy, Discord or a webhook of your own when a run finishes, fails or is stopped, when the queue is empty, or when a vast.ai run needs you.
  - **When the queue is empty** can put the PC to sleep, hibernate it, shut it down or run a command, once, after a 60 s countdown you can cancel, and never while anything still runs.
  - See [Getting started](RulzTrainer-Getting-started).
- **4.14.0: Copy to ComfyUI.** Monitor > Log & files and Previous Runs > Saved files can copy the picked LoRA straight into your ComfyUI `models/loras` folder, in a subfolder per model family. The gear button sets the folder, and **Detect** finds a ComfyUI in WSL through the RulZ ComfyUI Launcher. A different file of the same name asks whether to replace it or keep both. See [ComfyUI](RulzTrainer-ComfyUI).
- **4.13.0: Run again and compare settings on Previous Runs.**
  - **Open in Train tab** fills the Train tab with a past run's settings (with Undo), **Queue again** re-queues ticked runs with the same seed, the next seed or a seed list, on this PC or the Fleet, and **Compare settings** lists only the settings that differ between two to four runs.
  - History records now keep every setting and the training seed. See [Previous runs](RulzTrainer-Previous-runs).
- **4.12.2: RulZ Music Trainer instances are left alone.** Finding running instances and picking one for a command skip instances that RulZ Music Trainer 0.8 set up (a `rulz-music-` label or `RULZMUSIC_` settings), so the two apps can share a vast.ai account without taking each other's instances.
- **4.12.1: The last fine-tune window is freed at a window change.**
  - The previous window's fp32 weights (4 bytes per weight: 11.6 GiB for a 3.12B-weight window) stayed on the GPU until the next window's first step, because the learning-rate reader still named the old optimizer.
  - That also made 4.12.0's re-plan read too little free memory, so on the run it was made for it would have kept 8 windows; with the leftover gone the same layout re-plans to 6 at the measured cost (CPU test).
  - The "in use on the GPU" figure at a window change should now stay about the same at every change. Not yet run on a GPU.
- **4.12.0: Fine-tune windows sized from measured memory.**
  - With *Window VRAM* at 0 (auto), a full fine-tune now measures what its first window really took per weight and, once, at the first window change, packs the other windows again into the memory free at that moment less 8% of the card.
  - Fewer windows mean shorter cycles, so LoRAs are saved more often. If the first window cost more than planned, the later windows get smaller instead. A typed window size is never changed.
  - Why: on a 96 GB card a keel3 fine-tune planned 25 bytes per weight, measured about 20 and left about 21 GB unused. Not yet run on a GPU. Use 4.12.1: in 4.12.0 the previous window was still on the card when the free memory was read, so the re-plan would rarely have reduced the windows.
- **4.11.0: Faster Keel, and kept blocks checked before training.**
  - Keel's gauge preconditioner now handles LoRA pairs of the same shape in batches instead of one pair at a time (same results to rounding): on an RTX 5090 with a rank-64 Krea 2 LoRA at 1 MP, 1.285 -> 1.200 s per step (-6.6%), more on a slower CPU.
  - Automatic kept blocks (`checkpoint_keep_blocks: -1`) now runs its predicted count for real before the first step and steps it down if it runs out of memory, makes the allocator retry or leaves too little free; it never raises the count.
  - With activation offloading the old prediction ran out of memory at step 1 and the run went on with fewer blocks; now that run is 7.8% faster. The step profile no longer counts the optimizer's range as GPU work.
  - Measured notes for activation offloading, compile with block swap (-10% with 14 blocks swapped) and the `int8` backward (-18% against the default). See [Models and memory](RulzTrainer-Models-and-memory).
- **4.10.0: Charts by time.**
  - A **Steps / Time** switch on the Monitor, Previous Runs and Fleet comparison charts draws them against training time (the optimizer steps' own seconds: probes, samples, sweeps and saves left out), to see which settings learn faster per minute.
  - Each run now records its training time, kept through a resume and per race configuration; runs from before 4.10.0 are left out in Time mode with a note.
  - Also fixed: Fleet loss charts numbered the steps of runs longer than 2000 steps from 1. See [Previous runs](RulzTrainer-Previous-runs#steps-or-time).

</details>

<details><summary>Versions 4.0 to 4.9</summary>

- **4.9.0: Faster int8 backward.**
  - With `int8_backward: int8`, the backward's int8 matmul and rescale run as one fused kernel that reads the int8 weight as stored (no weight copy per call), with bit-identical results.
  - Measured on an RTX 5090 with Krea 2 at 1 MP, every block checkpointed: 1.42 -> 1.34 s per step (-5.6%), 0.23 GB less peak memory. The default exact `bf16` backward is unchanged (a fused kernel for it was slower than cuBLAS).
  - `RULZ_INT8_GRAD_TRITON=0` turns the new kernel off. See [Models and memory](RulzTrainer-Models-and-memory).
- **4.8.0:** **Keep attention outputs** (`checkpoint_save_attention`, experimental, off by default): with gradient checkpointing, checkpointed blocks keep their attention results so the backward's recompute skips attention, with the same results.
  - Measured on Krea 2 with every block checkpointed: 2.5% faster per step at 1 MP and 5.8% at 2 MP, for 1.3 / 2.6 GB more memory; no gain at 1 MP with automatic kept blocks.
  - Works with torch.compile; block-swapped blocks keep plain checkpointing; not for SDXL. See [Models and memory](RulzTrainer-Models-and-memory).
- **4.7.0: Fixes from the sixth Fizgig review.**
  - A regularisation size group worth less than one picture per epoch now trains, in proportion (before, it never did); the same for a capped dataset. Starting a run on a folder of PNGs is faster: the orientation is read without decoding each picture.
  - A saved LoRA no longer carries your folders, file paths, prompts, captions or trigger word in its metadata, and it now has the usual kohya training fields (seed, learning rate, scheduler, optimizer, steps, batch, resolution).
  - Block swap pins its weights only when the RAM plus 4 GB stays free, and falls back to ordinary memory when pinning fails. Automagic's learning rate is read every 20 steps instead of every step.
  - Not yet tried on a real model.
- **4.6.0: Watch the reward stage step by step.**
  - **Probe every (reward steps)** in the reward stage's section runs the likeness probes on the stage's own cadence (1 = after each reward step), even with **Probe every** 0.
  - These probes only watch and never end the stage. After each one the log and the Monitor show how many points the likeness moved since the stage began and how much the probe pictures changed.
  - With Steps 0 and a LoRA in **Resume from** this watches a finished LoRA being reward-tuned. Not yet tried on a real model. See [Second stage: likeness reward fine-tuning](RulzTrainer-Training-options#second-stage-likeness-reward-fine-tuning).
- **4.5.0: Rent vast.ai GPUs and send runs there.**
  - A **Rent GPUs** tab searches vast.ai with every filter of its own search page, rents, starts, stops and destroys instances, and shows the credit left and when it runs out at what bills now.
  - **Run on: vast.ai** on Train, Dataset, Monitor and the wizard sends the run to a running, stopped or new instance: it uploads the local model files (directly or over a Hugging Face bucket) and the datasets, checks the settings there, starts the run, downloads the results, then stops (default), destroys or keeps the instance.
  - Also: help texts no longer cover the options of an open dropdown. Not yet tried on a real rental. See [Rent a GPU and send a run there](RulzTrainer-Cloud-and-remote#rent-a-gpu-and-send-a-run-there-450).
- **4.4.0: Test LoRAs tab.**
  - Renders finished LoRAs from your runs side by side on the same prompts and seeds, at several strengths, scores every picture on the trainer's likeness scale and names the best strength per LoRA and the winner; optional seed soups join as one more LoRA.
  - Runs on this PC's GPUs or on a vast.ai instance (downloaded when it ends); exports the grid, a spreadsheet and a PDF. See [Test LoRAs](RulzTrainer-Previous-runs#test-loras).
  - Unit-tested only: not yet run on a real GPU or a real instance.
- **4.3.0: Region sweeps in the Fleet's Compare.**
  - Ticking two or more Fleet past runs and clicking **Compare** now also charts their region sweeps: pick a region (subject, face, hair, skin, clothes, background) and switch training and held-out pictures on or off, held-out dashed, one colour per run, from each run's downloaded logs.
  - Runs with no downloaded sweeps are named. Light mode and phone width of the new chart not looked at yet.
- **4.2.0: Change save folder.**
  - The [Previous Runs](RulzTrainer-Previous-runs#save-folder) and Fleet tabs each have **Change save folder**, so run history and Fleet downloads can live in another folder, on another drive for example.
  - When the old folder holds data you pick **Move it there** or **Start fresh there**. A move is journaled: it renames in one step when it can, else copies, checks every file's size, switches over, then deletes the old copy; a move that stops resumes.
  - A folder that goes missing (an unplugged drive) is never quietly recreated; the page says so. Not tried yet on a large real history, a network share, or a move across drives.
- **4.1.1: Block swap estimate fix.** Block swap keeps two swapped blocks on the GPU while it streams them, so swapping N blocks frees only N - 2 blocks' worth of memory. The Wizard's estimate (and MiniMax H3's own count) assumed all N, so a card a little short got 1-2 swapped blocks that freed nothing; it now plans 2 more. The plan from your own finished runs already counted this. A count, not a measurement.
- **4.1.0: Fixes from an audit.**
  - Portrait phone clips that store their rotation in the video's display matrix are no longer trained sideways. A run that stops with an error now saves a training state that resumes at the right step and learning rate, and training states keep the identity/body alignment projector.
  - Resuming in the same job folder keeps the earlier logs as `train_segment<N>.log` instead of overwriting them. Flip augment no longer re-encodes latents that already exist, clip frames take less memory, and the Previous Runs page scans old runs once in the background.
  - On vast.ai: Stop and Kill are never sent twice after a dropped connection and only act on the job you meant, Kill also ends the probe process, hung ssh calls give up after two minutes, model downloads time out instead of hanging, and a dataset sent again keeps the old copy until the new one is in place.
- **4.0.0: UI audit: correct, shorter, easier.**
  - Every setting description, hint, wizard reason and Help paragraph was checked against the code; wrong ones are fixed (for example: Automagic and Keel do apply weight decay, only Hull ignores it; cuDNN attention is first on RTX 40 and 50; the turbo LoRA list now includes FLUX.2 Klein 9B and SDXL DMD2; the gold scorer is AdaFace) and long ones are cut to what you need to choose a value.
  - Every Train tab setting has a short description.
  - The **Wizard** has seven pages: Extras and a separate **Review & start** page that lists problems first, with a button at the top to jump there; Start stays off while the review shows an error, Enter moves on from the first page, model cards say whether the model fits your GPU, and a notice points to the Dataset tab when there are no datasets.
  - Wizard fixes: the one-GPU line no longer overwrites two-GPU picks, probes no longer use CFG 1 on models without a turbo LoRA, the steps reason gives the real epoch count, and the Save as path follows the job name until you type your own.
  - On the **Train tab** a few settings moved to where people look for them (Save LoRA as, out-of-memory retries, weight noise, the fine-tune switch), the LR schedule greys out for Automagic and Keel, and an epoch readout sits under Steps.
  - **Dataset** captions edit the same-name `.json` for Ideogram 4 and FIBO; **Samples** says when the grid is cut; **Clear queue** asks first. Training itself is unchanged.

</details>

<details><summary>Versions 3.40 to 3.56</summary>

- **3.56.0: Ideogram 4 community defaults.**
  - For an Ideogram 4 character LoRA the setup wizard now picks what most community trainers reported in June 2026: a LoKr at factor 4 (full rank, files about 1 GB), Automagic 3 starting at 1e-5 (AdamW 8-bit at 5e-5 when isolation is on), logit-normal timesteps, 512 + 768 + 1024 px buckets, batch size 1, about 200 steps per picture (3000 to 8000) and a checkpoint every 250 steps, because some middle checkpoints fail while their neighbours are fine.
  - Style LoRAs get AdamW 8-bit at 8e-5. A new Ideogram 4 setup previews without the TurboTime LoRA (20 steps, CFG 7), since reports say the turbo LoRA wrecks character LoRAs; saved configs keep their own setting.
  - The caption, sample and ComfyUI texts now say that caption format is disputed (plain captions work for one character, JSON boxes are needed for several), that boxes are `[y_min, x_min, y_max, x_max]` in 0-1000, and that final checkpoints are best judged in ComfyUI with the LoRA on both the main and the unconditional model.
  - **Community evidence, not yet run in RulZ AI Trainer.**
- **3.55.0: Weight noise (opt-in, off by default).**
  - New `weight_noise` setting: after every optimizer step, small random noise of that sigma is added to the LoRA / LoKr weights. Ported from the ai-toolkit-perceptual fork, whose authors report better likeness and less overcooking on small datasets; not yet measured in RulZ AI Trainer.
  - Try 0.0125 in *relative* mode (noise scaled to each weight tensor's size); *Keep weight norm* stops the weights growing on long runs. It has its own random seed, so nothing else in the run changes; it can vary per configuration in a race; the train log shows the weight and noise norms.
  - Greyed for OFT and full fine-tunes.
- **3.54.0: MOSS-Image wizard defaults from community reports.**
  - For a MOSS-Image character run the setup wizard now sets `timestep_sampling: reference` (MOSS's own high-noise curve) with shift 1, weight decay 1e-4 (the trainer's default is 0.01), 512 + 768 + 1024 px buckets on cards with 12 GB or more (capped by your photos' size) and `sample_skip_layer: -1`, because the trainer trains block 22 and skipping it while sampling strips that likeness.
  - Full-quality MOSS previews (no turbo LoRA) render 25 steps at CFG 3.5 instead of 20 at 3.0. Rank 32, adamw8bit and 1e-4 are unchanged, and so are other models. The values follow the model you pick and are given back when you leave MOSS; a loaded config keeps its own.
  - The Train tab gains *Weight decay* and *Skip layer* fields. Community values, not yet compared in a RulZ AI Trainer run.
- **3.53.0: Region sweeps in races, and faster sweeps.**
  - A configuration race now gives each configuration its own region sweep, measured against its own first sweep, with the same photos held out of every configuration (report only: race sweeps never stop the run or save a held-out best).
  - The Monitor, Fleet, the run report and Previous Runs show them per configuration. Sweeps batch a picture's three noise levels and same-size pictures together (up to 12 at a time) and keep the pictures in memory between sweeps (up to 4 GiB).
  - The form now names the cheaper sweep settings. Unit-tested only; never run on real GPUs or timed yet. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **3.52.0: Render on this PC with several GPUs.**
  - The Fleet card's GPU list now takes more than one GPU: the helper loads the model once on each chosen GPU and splits every round's pictures between them, so a round comes back sooner.
  - Probes use a fixed even split (two kinds of card can make slightly different pictures); samples are split by each GPU's measured speed.
  - A GPU that fails or stops answering is left out for the rest of the run and its pictures go to the others when that still fits the round's deadline; otherwise the instance renders the round, as before.
  - With one GPU nothing changes. Unit-tested only; never run on real GPUs yet. See [Cloud and remote](RulzTrainer-Cloud-and-remote).
- **3.50.0: Split region sweeps with the training GPU, and probes go first.**
  - New switch `sweep_split` (*Split the region sweeps with the training GPU*, off by default, needs `sweep_async`): on a big dataset a sweep on the second GPU could take longer than the sweep interval, so training waited for it.
  - Each sweep's pictures are now divided: the second GPU reads the held-out pictures and as many others as it can finish before the next sweep is due, the training GPU reads the rest at once between steps, and the two halves make one sweep row.
  - If the second GPU keeps up, training never pauses; after a late sweep its share shrinks. Separately, the second GPU now reads a sweep one picture at a time and runs a probe or sample round in between, so a long sweep no longer holds probes back.
  - Unit-tested only; never run on real GPUs yet. See [Training options](RulzTrainer-Training-options).
- **3.49.1: Region sweeps for older vast.ai runs on Previous Runs.**
  - vast.ai runs first listed under 3.46.0 showed no region sweeps on Previous Runs (only on the Fleet tab): a finished run's Fleet record never changes, so its history record was never rebuilt with the sweeps and training maps 3.47.0 added.
  - Those runs are now read once more from their download folder and get both; the label you gave them is kept. See [Previous runs](RulzTrainer-Previous-runs#region-sweeps-and-training-maps).
- **3.49.0: Add a training dataset as references.** Under the Face references and Body references fields (Likeness section and the wizard), a new button lists the datasets ticked for the run; choosing one adds its folder as a new line (a folder counts as all its images), skipped if already listed. It is greyed out until a dataset is ticked. Typing paths works as before. See [Character LoRAs](RulzTrainer-Character-LoRAs).
- **3.48.0: Scale LR to alpha = rank.**
  - A new checkbox under Learning rate (Wizard and Train tab, off by default).
  - With alpha different from rank, the learning rate you enter is taken as the rate at alpha = rank and the run trains at rate x rank / alpha, with weight decay divided by the same, so it behaves like alpha = rank: rank 16, alpha 1 and 1e-4 train at 1.6e-3 with weight decay 0.01 / 16.
  - It is greyed out, with the reason, for Automagic, Keel and Hull (they set their own rate), a full fine-tune, LoKr, OFT and alpha = rank. The saved config keeps the rate you entered; the alpha note, review, start log and run report show the rate trained at, and resuming after switching it moves the saved rates to the new setting.
  - See [Training options](RulzTrainer-Training-options).
- **3.47.0: Region sweeps and training maps on Previous Runs.**
  - The ticked runs' region sweeps are drawn on one chart (a region at a time, training pictures solid, held-out dashed) and their training maps are shown side by side at the same step, on one colour scale.
  - Each run's sweeps are kept in its history record and its training maps are copied into the history when the run ends, so both stay after the job folder is reused. See [Previous runs](RulzTrainer-Previous-runs#region-sweeps-and-training-maps).
- **3.46.0: vast.ai runs on Previous Runs.**
  - The runs on the vast.ai instances the Fleet tab watches are listed beside this PC's, with a **Where** column (*This PC* or *vast.ai · RTX 5090*), so they can be compared on the same charts and exported.
  - Probe images and *Saved files* appear once the run's probes or files are downloaded; a run still training is updated as the Fleet records it. *Remove from history* hides a vast.ai run from the list only.
  - See [Previous runs](RulzTrainer-Previous-runs#runs-on-vastai).
- **3.45.0: Second GPU status on the Monitor.**
  - While a run uses the second GPU (probes, samples, training maps or region sweeps), a **Second GPU** tile beside the GPU tiles shows what it is doing: *Loading models*, the job it is on with the step whose weights it reads and how long it has run, the next job queued and how many of each it has done; then *Waiting for work*, and at the end *Stopped*, or *Failed* when everything went back to the training GPU.
  - Saved in `status.json` as `second_gpu`.
- **3.44.0: Remove fleet runs and delete their files.**
  - Under Past runs on the Fleet tab, **Remove** (for the ticked runs) and **Remove and delete files** (in a run's details) drop runs from the list and move their downloaded folders on this computer to the Recycle Bin, after a confirmation that lists each run's MB.
  - Files on the instance are not touched; a run that is still going or being downloaded is skipped.
  - **Forget this run** still keeps the files.
  - Also on the command line: `rulz_fleet.py run NAME --delete`. See [Cloud and remote](RulzTrainer-Cloud-and-remote#several-instances-at-once-the-fleet-310).
- **3.43.1: `maps_async` and `sweep_async` now start on the second GPU.** In 3.43.0 the second GPU's process stopped before loading its models whenever maps or sweeps were on (its log: "digest sent was rejected"), so they always ran on the training GPU. The pictures they need are now sent in a form a separate process can read. Probes were not affected.
- **3.43.0: Samples, training maps and region sweeps on the second GPU.**
  - Four separate switches now move work to an idle second GPU of the same machine while training goes on: `probe_async` (probes, as before), and new `sample_async` (sample rounds), `maps_async` (training maps) and `sweep_async` (region sweeps).
  - All are off by default and share `probe_device`. Each job reads the LoRA as it stood at its step and is recorded when it comes back, up to one interval later; a held-out best saves exactly the weights that were swept.
  - The second GPU holds the sampling model for samples and probes and the trained model for maps and sweeps (two models when `sample_model_path` is set; if the second one does not fit, maps and sweeps stay on the training GPU).
  - If the second GPU's process fails, everything goes back to the training GPU and the jobs it had out are redone. Not used in a race, a fine-tune or with `multi_gpu`. Unit-tested only; never run on real GPUs yet.
- **3.42.0: What your learning rate means when alpha is not rank.**
  - A LoRA's updates are scaled by alpha / rank, and RulZ AI Trainer keeps alpha = rank. So a rate copied from a tool that trains at another alpha acts very differently here: OneTrainer's presets (rank 16, alpha 1, 3e-4) act like 1.9e-5, about a fifth of the usual 1e-4.
  - When alpha differs from rank, a hint under Learning rate (Wizard and Train tab) now gives the rate it acts like at alpha = rank, warns when that is more than 3x off the model's recommendation, and the start log, the run summary and the run report say it too.
  - Automagic, Keel and Hull set their own rate, so no number is given for them; under isolation, AdamW's rate is used. Nothing about training changes. See [Training options](RulzTrainer-Training-options).
- **3.41.0: Run reports from the Fleet tab, and region sweeps in every report.**
  - A **Run report** button on each instance card (its running run, else its newest), in a run's details, and for the ticked Past runs downloads what the run's folder still lacks (logs and settings, probe images, training maps), then makes the summary picture and the PDF and sends them to your browser.
  - A gone instance or a failed download still gives a report from the files already here, with a warning that says what was missing.
  - The report itself gains a **Region sweeps** page (the training-minus-held-out gap per region, one chart per region, and a table of every sweep), a **Region watch contrast** page, a per-region gap chart in the summary picture, and a note when a region's gap grew by 15 points or more to 15 or more, which can mean that region is being memorised.
  - See [Cloud and remote](RulzTrainer-Cloud-and-remote#run-reports-on-the-fleet-tab-3410) and [Training options](RulzTrainer-Training-options#run-report).
- **3.40.1: Fix: Render on this PC stays in its own folder.**
  - The helper named its temporary folder after the run token the instance sends, then wrote pictures into it and deleted it afterwards. A faulty or spoofed instance could have sent a token that pointed outside that folder.
  - The folder is now named by a hash of the token, only real round names are picked up, and every folder is checked to stay inside the helper's own before anything is written or removed.
- **3.40.0:** **Resolution shift** (`resolution_shift`, off by default). Bigger images need training at noisier steps: the OneTrainer community found that 1024 px barely learns without a higher shift, and Black Forest Labs' models sample with one that grows with image size.
  - Until now RulZ AI Trainer only had that inside *reference* timestep sampling, which also swaps in the model's own noise curve.
  - The new switch shifts any other sampling choice (logit-normal, sigmoid, ...) by the image's size: about x1.9 at 512 px and x3.2 at 1024 px, using the model's own sampler numbers for Krea 2, Qwen-Image 2.1, FIBO, FLUX.2 Klein and Ideogram 4.
  - Timestep shift, buckets, the curriculum and clean share keep working. It does nothing on SDXL and MiniMax-H3-Image. The wizard suggests it for Krea 2, Qwen-Image 2.1, FLUX.3 Klein, MOSS-Image, Ideogram 4 and FIBO.
  - Not yet measured in a training run here. See [Training options](RulzTrainer-Training-options#noise-levels-timestep-sampling).

</details>

<details><summary>Versions 3.20 to 3.39</summary>

- **3.39.1: Render on this PC: more time, faster copies.**
  - A probe sent to your PC now has until about the next probe is due (1.5 times the time between the last two probes), not 3 times the instance's own render time, so a slower card or link no longer misses every round; one still out when the next probe is due renders on the instance, and training never waits longer than before.
  - The helper copies each round's LoRA over 4 connections at once (84 MB in 8–19 s instead of about 100 s on a vast.ai host), and its log shows how long each step of a round took.
- **3.38.3: Fix: Render on this PC stuck on Preparing.** On Windows the helper sat at "Fetching the prompts' text embeds" until it was turned off: the way it watched for the WebUI closing it held up its first load of torch. It now checks without blocking, and goes on to load the model.
- **3.38.2: Fix: Render on this PC could look quiet.** The instance read the helper's heartbeat file only when its file time or size changed, so a beat rewritten within one file-time tick at the same size went unseen and renders stayed on the instance. A heartbeat that looks stale is now read again. (This also made the 3.38.0 release build fail: 3.38.0 has no download; its block audit is in 3.38.1 and later.)
- **3.38.1: Fix: Render on this PC stuck on Connecting.** The helper's look-up of the instance (`vastai show instances`) hung until its 120 s limit on every try, so the card showed "vastai show did not answer in 120 s" and never got further. The vastai CLI now runs with its input closed and answers in a few seconds.
- **3.38.0:** **Block audit** (report only): every N probes the likeness prompts render again once per block group with that group's LoRA switched off, at the same seeds, and each group's paired score drop is logged, shown on the Monitor and drawn in the run report, so you can see which blocks carry the likeness.
  - Settings `block_audit_every` (0 = off), `block_audit_groups`, `block_audit_seeds`; see [Training options](RulzTrainer-Training-options#block-audit-block_audit_every-3380).
  - Training does not change.
  - **Not yet run on a real model.**
- **3.37.0:** **Samples and probes on your PC**: a run on a vast.ai instance can hand its samples and likeness probes to a GPU in your own computer while it keeps training (Fleet tab, **Render on this PC**; see [Cloud and remote](RulzTrainer-Cloud-and-remote#samples-and-probes-on-your-pc-3370)).
  - The instance renders a round itself whenever the helper is late, gone or on different code. New setting `remote_render` (`auto` by default, `off`).
  - **Not yet run on a real instance or GPU.**
- **3.36.0:** From a review of OneTrainer: new **learning-rate schedules** `rex` and `cosine_restarts` (*Restart cycles*), a **Final lr share** the falling schedules end at instead of 0, and a **Warm-up share** (a fraction of the steps, replacing *Warmup steps* when above 0).
  - **Adam beta 1 / beta 2 / epsilon** for AdamW and AdamW 8-bit (defaults unchanged: 0.9 / 0.99 / 1e-8). Each dataset gets a **Loss weight** and a **Per epoch** cap (at most N of its pictures per epoch, a fresh draw each epoch, steps per epoch unchanged).
  - Ideogram 4 runs warn when most captions are short plain text. Z-Image and FIBO 2 compute their rotary embedding without complex numbers (friendlier to torch.compile). Defaults train exactly as before.
  - **Not yet run in a real training.**
- **3.35.2:** Fix: the **best** marker on the Region watch's *Subject* chart (and the *Keep the held-out best* checkpoint) could stay on an early sweep while the held-out line kept rising slowly, because a new best had to beat the old one by more than 0.5 points.
  - The best is now the highest held-out score. *Stop after N sweeps without a better score* still waits for a rise of more than 0.5 points, so a slow creep does not stop the run early.
  - With *Keep the held-out best* on, that checkpoint is now saved at every rising sweep.
- **3.35.1:** The Monitor's **Log** box on the *Log & files* view now ends just above the action bar, so scrolling the log no longer scrolls the whole page and the run strip and tiles stay in view. It refits when the window is resized or *Saved files* is folded. On windows too short for what sits above it (narrow screens, phones) the page still scrolls.
- **3.35.0:** Ports from Fizgig 9.7: pictures with a colour profile other than sRGB (iPhone Display P3, Adobe RGB, ProPhoto, CMYK) now train in their real colours, and 16-bit grey pictures no longer train as almost white; caption files saved as UTF-16 (PowerShell, Notepad "Unicode") or Windows-1252 no longer stop a run.
  - **LoRA Isolation** with an Automagic or Keel pick trains with AdamW instead (its pull-back drove Automagic's rate to the floor in Fizgig's runs). Krea 2's VAE uses less memory on a picture.
  - Automagic 4 shows its *working rate* (rate x mean brake) in the log and on the Monitor. Start checks the resume folder first. New, off by default: **Repeats from folder names** (`10_portraits` trains 10 times per epoch) and **One caption per line** (each caption line is its own caption, one drawn each time).
  - **Not yet run on a GPU or a real model.**
- **3.34.0:** New model: **Z-Image** (Tongyi-MAI, 6B), Base and Turbo, for LoRAs and full fine-tunes. Pick *Z-Image* (Base) or *Z-Image-Turbo*; *Trained as* (`zimage_variant`) reads Turbo from the name, and a De-Turbo model counts as Base.
  - Turbo LoRAs train with Fizgig's training adapter (on while training, off in samples, never saved; ostris' v2 adapter can be picked by path), Base trains without one. Samples: Turbo 8 steps at CFG 1, Base 25 steps at CFG 4 with a negative prompt.
  - It uses the Qwen3-4B text encoder and the FLUX.1 VAE, trains the 30 main layers, and saves LoRAs that load in ComfyUI. Use *timestep sampling: reference* (the wizard sets it).
  - The automatic quantization thresholds are estimates.
  - **Not yet run on real Z-Image weights, a GPU or in ComfyUI.**
- **3.33.0:** New model: **FLUX.2 Klein 4B** (Black Forest Labs, 4B; Apache 2.0, not gated), its own entry next to the 9B. Pick *FLUX-2-Klein-4B-Base* to train and *FLUX-2-Klein-4B* (the 4-step distilled model) for samples.
  - It uses the 9B's loaders, VAE (cached latents are shared) and LoRA format, with the Qwen3-4B text encoder and 25 blocks (5 double, 20 single). The trainer tells the two sizes apart from the file itself and refuses the other size's file with a message naming the right entry.
  - Base samples take 50 steps at CFG 4.0; there is no turbo LoRA for 4B. The automatic quantization thresholds for 4B are estimates.
  - **Not yet run on real 4B weights, a GPU or in ComfyUI.**
- **3.32.0: Photos and clips train different layers in one run (MiniMax H3, PAN 2).**
  - New settings `still_lora_targets` and `still_lora_blocks` name the LoRA layers and blocks a batch of photos trains; clips still train everything. With *Feed-forward only*, photos stay off the layers that make motion.
  - On a batch of photos the other layers still act and pass the gradient through but take none, so an optimizer step of photos alone does not move them. A new **Training data** menu beside the model (video models only) fills this in: *Video only*, *Photos only* or *Photos + video (mixed)*.
  - A run with no clips uses the photo settings as its LoRA layout. Not available for configuration races or full fine-tunes. Unit and WebUI tested only, not yet run on a GPU.
  - See [Training options](RulzTrainer-Training-options).
- **3.31.1: The header fits on a phone again.** While a run was going, the run strip's long log line widened the header past the screen, so the logo, version, disk chip and theme button slid off to the right and the strip's text ran off the edge. The strip is now held to the screen width; its lines wrap or end in "…".
- **3.31.0: Faster SDXL training and previews.**
  - SDXL steps were held back by the CPU, not the GPU: thousands of small GPU calls per step, with the GPU idle about three quarters of the time on a Windows PC. SDXL now takes `compile_model` (torch.compile of its 70 transformer blocks; auto turns it on for runs of 100 steps or more, the first few steps are slow while it compiles).
  - LoRA layers no longer multiply by 1.0 when alpha equals rank, which saves calls on every model with identical results. After loading SDXL in int8 the log says that bf16 is faster for SDXL and fits in about 5 GB.
  - Measured on an RTX 5060 Ti at 512 px: a step went from 1.44 s (bf16) to 0.83 s with compile, 0.48 s with gradient checkpointing also off, against 2.4 s with int8_convrot; three 1024 px previews took 11.3 s instead of 16.2 s.
  - Two GPUs in data parallel are still slower than one for SDXL. See [Troubleshooting](RulzTrainer-Troubleshooting#sdxl-trains-slowly-and-the-gpu-load-is-low).
- **3.30.0: Monitor side columns on wide screens.** On a screen 1640 px or wider, the Monitor's status tiles (Status, Stage, Step, Loss, Learning rate, Time left) stand in a column at the right edge, and the GPU, disk and memory tiles in one at the left. Both stay in view while the page scrolls, between the header and the action bar. Narrower screens keep the rows above the view switch.
- **3.29.0: SDXL previews in 8 steps.**
  - SDXL samples and probes now use Tianwei Yin's DMD2 LoRA (`turbo_lora: auto` downloads `tianweiy/DMD2` `dmd2_sdxl_4step_lora.safetensors`) at 8 steps, CFG 1, with an LCM sampler, which is picked automatically while a turbo LoRA is attached.
  - Set `turbo_lora` to empty for the old 30 steps at CFG 6 with Euler. Sampling-only LoRAs in the kohya layout (`lora_unet_...`) now load, including LoRA parts on conv layers (DMD2 has 49 of its 788 there).
  - With single files and no diffusion model file set, SDXL downloads `sd_xl_base_1.0_0.9vae.safetensors` from `stabilityai/stable-diffusion-xl-base-1.0` (SDXL 1.0 with the 0.9 VAE, 6.9 GB).
  - DMD2's 788 modules were checked against the real SDXL layout; the previews have not been rendered on real weights or a GPU yet.
- **3.28.0: New name, look and icon.** The app is now called **RulZ AI Trainer** wherever its name is shown. Its folder, package, release tags and the vast.ai template names stay RulzTrainer. The WebUI and the app windows have the same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. It has its own icon, a dumbbell.
- **3.27.0:** **Keel on Automagic 3** (`optimizer: keel3`, and `keel3_fb` for the face and the body). It has the same Keel machinery (gauge preconditioner, cautious mask, noise bands, consensus gate, lookahead, token gain) on Automagic 3's learning-rate controller, the one ostris advises where Automagic 4 is unstable.
  - There is no sensitive-weight cap, and no Vote or Max lr change setting. Unit-tested only; not run on a real model yet. See [Training options](RulzTrainer-Training-options).
- **3.26.0: SDXL on an int8 UNet, and settings a model cannot use are greyed out.**
  - SDXL now takes `transformer_quant` int8 or int8_convrot: the linear layers of the UNet's transformer blocks are stored in int8 (about 3 GB instead of 5), the LoRA file is unchanged; nvfp4 stays refused.
  - For every model, picking it in the WebUI greys out what it cannot use, on the Train tab and in the Wizard, with an orange "Not available for ..." line saying why: SDXL's refused settings (training maps, activation offload, block swap, the keel_fb / hull optimizers and so on) are reset once with a message and removed from their lists; settings a model simply ignores (the sampling shift and skip-layer guidance outside MOSS-Image, SDXL's prediction options elsewhere) are greyed out but keep their value.
  - The run-start check reads the same table. SDXL int8 has not been run on real weights or a GPU yet.
- **3.25.0: Probe prompt presets of your own, and tidy dataset rows.**
  - Save a face or body probe prompt as a named preset with the bookmark button beside the preset lists; your trigger word and subject are kept as placeholders, so a later run fills in its own, and the delete button removes one.
  - The dataset rows on the Train tab are one line again: their help shows as tooltips instead of text squeezed into the row. Checked in the WebUI. See [Training options](RulzTrainer-Training-options#probe-prompt-presets-and-the-prompt-check).
- **3.24.0: Changes from the community's training logs.**
  - The self-tuning optimizers' rate floor (`automagic_min_lr`, for Automagic 3, Automagic 4 and Keel) is now 2e-5, not 1e-8: ai-toolkit users saw Automagic's rate sink until learning stopped on MiniMax H3, Qwen-Image 2.1, FLUX.3 Klein, MOSS, FIBO 2 and Ideogram 4, and a 2e-5 to 3e-5 floor fixed it.
  - A floor at or above the learning rate drops to a fifth of it, and the log warns once when the rate has sat on its floor for 100 steps. Set it to 1e-8 for the old behaviour (Keel's measured results used it).
  - Picking Automagic 4 logs a warning: its ai-toolkit author advises Automagic 3 for now. MiniMax H3 runs with stills only and no **LoRA blocks** set now train blocks 20-49, which several trainers found keeps the video model's motion (all 50 blocks cut it by about half); `lora_blocks: all` trains every block.
  - Unit-tested only; not run on a GPU. See [Training options](RulzTrainer-Training-options).
- **3.23.0:** **New model: SDXL** (experimental).
  - LoRA training of the SDXL UNet (attention of both attention layers, feed-forward and the transformer projections, 70 blocks) from the `stabilityai/stable-diffusion-xl-base-1.0` diffusers folder or one all-in-one `.safetensors` checkpoint (finetunes such as Illustrious, Pony or NoobAI files; the VAE and both text encoders come from the same file).
  - It trains what OneTrainer, ai-toolkit and Fizgig train: the DDPM epsilon loss on uniform timesteps (`timestep_sampling: reference`, chosen automatically), or v-prediction / zero terminal SNR models with *SDXL prediction* (`sdxl_prediction`, auto reads it from the model).
  - Captions are cut at 77 tokens, buckets are multiples of 64 px, the VAE runs in fp32, and samples use 30 steps at CFG 6. LoRAs are saved in the kohya layout (`lora_unet_...` with alpha), which ComfyUI loads.
  - Settings SDXL cannot use are refused with an error naming them: block swap, model split, activation offload, attention localisation and the identity/body alignment, Keel's face gain, quantization, compile, fine-tune, LoKr/OFT/DoRA, text-encoder training, video.
  - Tested with the CPU test suite on small random models only: nothing has been trained on the real SDXL weights yet, and loading a saved LoRA in ComfyUI or A1111/Forge has not been tried.
  - See [Models and memory](RulzTrainer-Models-and-memory) and [ComfyUI](RulzTrainer-ComfyUI).
- **3.22.1: A full fine-tune no longer runs out of memory a few windows in.**
  - Each window change left the last window's weights on the GPU: its optimizer was still held while the next window came up, and Keel's (and Automagic 3's) gradient hooks tied it to its weights in a loop that only Python's occasional full garbage collection undid.
  - On Qwen-Image 2.1 (int8, Keel, a 48 GB card) memory grew about 7.5 GiB per window change and the fourth window failed at its first step. The old optimizer is now let go first, keeping only what the next window takes over (Automagic's adapted learning rate and sensitivity reference).
  - Each window change logs the GPU memory in use. Checked on the same setup: 6.8 GiB at every window change over two cycles and a save, 41.4 GB peak. A full-length fine-tune has not been run yet.
- **3.22.0: The block swap recommendation uses your own finished runs.**
  - The Wizard's block swap count was an estimate (the model's size, about 4.5 GB for a step, the adapter's counted size).
  - Every finished run now leaves a row in a small local record, and when the form's settings match a finished run of yours the Wizard picks the count from what that run measured, adjusted for a different block swap count or adapter; its reason names the run ("measured on your run ...") or says "estimated (no comparable finished run of yours yet)", and warns when that run's peak came within 1 GB of its card.
  - What is measured is the step the trainer measures at the start of a run, not the run's peak: with *Kept blocks* on auto the trainer fills the card's spare memory, so the peak follows the card and not the settings.
  - Failed, unfinished and short runs (under 100 steps) do not count. `python -m rulztrainer.measured` adds the runs from before this version (`--dry-run` lists them first). With no record the Wizard is exactly what it was.
  - Checked against faked and saved run files only: no training run has been planned from a measurement yet. See [Models and memory](RulzTrainer-Models-and-memory#the-block-swap-plan-from-your-own-runs).
- **3.21.0: A check run for the features that never ran on a real model.**
  - `python -m rulztrainer.checkrun` queues a set of short training runs (30 steps each), every one switching on one feature that was released after CPU tests only (the regularisation dataset, block swap at the Wizard's count for a rank-64 LoRA and a LoKr, `block_swap_compile`, activation offloading, `normuon`, `oft_scaled_lr`, out-of-memory recovery, `antelopev2`, `smplx_ratio`, a relay race with `race_pick`, the H3 Image likeness recipe, the run report), into the WebUI's queue or the fleet's, and `report` reads the finished job folders into a pass / fail table with each run's peak VRAM and step time beside a plain baseline.
  - `--list` and `queue --dry-run` show the plan without queueing anything. The check run itself was built and tested with made-up job folders and has not been run on a real model yet.
  - See [Training options](RulzTrainer-Training-options#check-run-try-the-untested-features-on-a-real-model-3210).
- **3.20.0: Regularisation dataset, a memory plan that counts the adapter, and one name per run.**
  - Three ideas from Fizgig's November changes.
  - *Regularisation dataset* (`reg_dir`, its own section on the Train tab): a second folder of captioned pictures of other subjects of the same kind (other people for a person) trains beside your own at its own loss weight, so the model's idea of the kind stays broad while the LoRA learns your subject.
  - Each epoch takes a share of the folder, by default as many as your own pictures, from a shuffled pass, so the whole folder comes up before a picture repeats; nothing that reads your subject (face analysis, crops, likeness references, the copy check, the loss watch) sees those pictures.
  - Not with LoRA Isolation or a full fine-tune.
  - *Memory plan:* the Wizard's block swap recommendation now adds what the run's adapter holds beyond a default rank-16 LoRA (its weights, gradients, optimizer state and weight average), so a LoKr or a high rank swaps more blocks; on Krea 2 a rank-64 LoRA with AdamW counts 3.4 GB more and LoKr factor 8 2.8 GB.
  - *One name, one run:* *Start training*, *Add to queue* and the vast.ai `start` command refuse a job name whose folder already holds an earlier run's LoRAs, training states or pictures, and name the next free one (`my_lora_2`); a run stopped in its first minutes leaves the name free, and resuming from one of the run's own states works as before.
  - Tested with the CPU test suite only: none of the three has run on a real model, a GPU or an instance, the memory figures are counts and not measurements, and Fizgig published no numbers for the regularisation dataset.
  - See [Training options](RulzTrainer-Training-options), [Models and memory](RulzTrainer-Models-and-memory) and [Getting started](RulzTrainer-Getting-started).

</details>

<details><summary>Versions 3.0 to 3.19</summary>

- **3.19.1: Download progress in the log, and the trainer's CPU in cores.**
  - A model download from Hugging Face during a run logged its opening 0% and then nothing until "Downloaded": the hub turns its progress bars off when the output goes to a file instead of a terminal, and the trainer's progress hook went quiet with them.
  - It now logs the bytes written, a line per 2% or 15 seconds. The run strip's "trainer CPU 127%" (a percent of one core, so past 100 whenever more than one core is busy) now reads "trainer CPU 1.3 of 11.5 cores", against the CPUs the machine allows (on vast.ai the container's CPU quota).
  - Tested with the CPU test suite; not yet seen in a real download on an instance.
- **3.19.0: Identity scoring from the ai-toolkit fork: SMPL-X proportions, an R100 face model, face checks and a copying watch.**
  - *SMPL-X proportions* (`body_score: smplx_ratio`) uses the same NLF fit as *SMPL-X body shape* but compares nine neck-to-knee measurements with the body references' median by log ratio; on one woman's photos and 26 runs it showed training progress about 1.5 times as clearly.
  - *Face score model* (`face_model`) can switch the likeness face score to ArcFace R100 (`antelopev2`, about 360 MB, downloaded once), which showed progress about 1.4 times as clearly with less seed noise; its numbers are on their own scale, and the dataset's face analysis, identity alignment and identity loss stay on `buffalo_l`.
  - A probe or sample picture with a second face at least 60% the size of the largest, or a face under 48 pixels, is now left unscored instead of scored against what may be the wrong person.
  - Each probe record also keeps how far its raw scores sit past the references' own level (`face_over` / `body_over` / `gold_over`, logged only), a sign of a LoRA copying its photos.
  - The [ComfyUI likeness nodes](RulzTrainer-ComfyUI) get the face model choice and the same face check, and keep the references' own scale when a loaded run used another face model or body score.
  - The defaults are unchanged apart from the face check. Measured by rescoring the saved probes of one character's 26 runs; neither option has been used in a training run yet.
  - See [Character LoRAs](RulzTrainer-Character-LoRAs).
- **3.18.0: Audit fixes: LoRA strength in ComfyUI, reused job names, face analysis, the fleet and the WebUI.**
  - Krea 2, FIBO 2.0 and Qwen-Image 2.1 LoRAs now carry alpha / rank inside their weights: ComfyUI reads no alpha from these files, so before, a LoRA whose alpha differed from its rank (rank 32, alpha 16) acted there at rank / alpha times the strength its samples showed (the default alpha = rank was unaffected).
  - A job name used again no longer makes the new run delete each checkpoint and training state it saves because of the old run's higher-numbered ones, and a fresh run leaves an earlier run's files alone.
  - A run without a working face detector (InsightFace missing or failing to start) no longer marks every photo "no face" for good, which made every later run train without face regions, crops and the identity loss until `recache`; those photos are looked at again.
  - Quantized text encoders run weight-only, as ComfyUI runs them (the captions are encoded again once), block swap quantizes a bf16 model on the GPU instead of the CPU (minutes for the 29-33B models), the FLUX.2 / FLUX 3 text encoders are 3.5 / 0.8 GB smaller, and PAN 2 reads its full 1536 caption tokens (its default negative was cut at 1024).
  - In a race, a configuration dropped by hand cannot win, the per-seed scores count lost body renders like the race's score does, and the run report shows the race's real winner.
  - WebUI: *Kill* also stops the probe process, *Stop* and *Kill* can no longer hit the run the queue starts next, an emptied number box takes the trainer's default (an emptied weight-average box switched the average off), and the Monitor reads only the new part of the log and asks `nvidia-smi` off the page's loop.
  - Fleet: a start whose connection drops is not sent a second time, a dataset is moved into place only once it is whole and is sent again (beside the old copy) when it changed here, and `pull` fetches a LoRA of the same size again when the run was made again.
  - Smaller fixes: norm offsets of two sampling LoRAs add up, VAE copies on the other GPUs are freed between renders, OFT and Keel no longer wait on the GPU in every layer, YAML `off` and quoted `'false'` read as meant, a misspelt `lora_save_dtype` is refused before the run instead of at its first save, clips from files that overstate their length no longer freeze at the end, and history, queue and resume files are written whole.
  - Found by an audit with several AI reviewers; tested with the CPU test suite (about 1,300 tests), not yet in a GPU training, on a real instance or with a LoRA loaded in ComfyUI.
- **3.17.0: Each Fleet instance can be opened, updated and rebooted.**
  - *Open WebUI* on an instance's card opens its own RulzTrainer page in a new tab, signed in through vast.ai's Instance Portal (the token is asked of the instance each time and never kept).
  - *Update RulZ AI Trainer…* in the card's menu shows the installed and the newest version and anything changed on the instance, then updates the code, installs the requirements when they changed and restarts its WebUI; it waits while a run goes, survives a dropped connection, and redoes an update that did not finish.
  - *Reboot the instance…* has vast.ai stop and start the container (the disk is kept; a running run is killed, and the dialog says so first), and the fleet waits up to 15 minutes before calling it out of reach.
  - On the command line: `rulz_fleet.py update ID`, `reboot ID`, `webui ID`. Tested against fake instances and local git checkouts; not yet run on a real instance.
- **3.16.0: Uploads that hold up, and a status line that shows a run is moving.**
  - Dataset uploads go one file at a time in 8 MB pieces: a dropped connection (a phone's screen turning off, a network switch) costs one piece, which is sent again after a pause, and the files already sent stay.
  - Before, everything picked went as one request, so 20 phone photos made one request of about 140 MB and any drop lost all of them, with nothing in the log. The uploader shows each file and the megabytes sent, names the dataset, keeps a phone's screen on while it works (over https) and asks before you leave the page.
  - While a run goes, the run strip has a second line: how long the current stage has run, how far it is when it says (the face references, model downloads and the other loaders now report it), the trainer's CPU use, how long since its status or log last changed, and the newest log line; it turns amber after 10 minutes with neither.
  - Before the first step the bar follows the stage instead of sitting at 0%. The Monitor's GPU, disk and memory tiles now show on every view, not just the Overview.
  - On a vast.ai instance whose CPU quota is below the CPUs it shows (24 shown, 11.5 allowed), the trainer caps PyTorch's CPU threads to the quota at start: there, embedding 111 reference faces with the gold face scorer on the CPU took 19 min 38 s against 53 s on an instance with room (the speed-up itself is not yet measured).
  - Tested in a browser on this PC and on a vast.ai instance (30 photos, about 200 MB, byte for byte); an upload from a phone through the tunnel link and a real run under the new line are not tried yet.
- **3.15.0: Fizgig's MiniMax-H3-Image likeness recipe and ostris' v3 MiniMax H3 adapters.**
  - The clean-end share (`clean_share`) takes a list with commas, one share per epoch, the last held. The Train tab's *H3 Image likeness* button sets Fizgig 9.7.0's Likeness optimization (`16.67,75,33.33,75,50,75`) with Automagic 4 at 2.5e-4 (also its ceiling), 0.25 MP and the reference timesteps; not measured here yet.
  - MiniMax H3's training adapter (*auto*) is now ostris' v3 for the base you train, FL2VA or Ref2VA (0.31 GB each), instead of circlestone-labs' FL2VA adapter on both; same layers and key names, not yet run in a training.
- **3.14.0: AdaFace is the gold face scorer.**
  - The second, held-out face recognizer the probes use when a run trains against ArcFace (*Gold face scorer*, *auto*) is now AdaFace instead of FaceNet; it downloads once (about 460 MB).
  - Tested on 2,940 saved probe pictures from 10 runs: it told two people apart as well as ArcFace and far better than FaceNet, ranked checkpoints more steadily than FaceNet in 8 of 10 runs, and kept more of the score on small faces in full-body pictures.
  - *FaceNet, always* is still there. The Monitor, run reports, Score sample folders (`--gold`) and the ComfyUI likeness nodes name the recognizer, and older runs still show as FaceNet.
  - The AdaFace weights are for non-commercial research use, like ArcFace's.
- **3.13.0: Train on video clips with PAN 2 and MiniMax H3.**
  - Put video files (`.mp4`, `.mov`, `.webm`, ...) in your dataset with a caption file beside each one, and set *Frames per training clip* (`train_frames`) above 1. Each video then trains as a short clip at 24 frames per second, and pictures in the same folder still train as stills.
  - This works on the original MiniMax H3 video model, not on MiniMax-H3-Image or P-H3-Image.
  - **MiniMax H3 samples and probes can now be clips** too (*Frames per sample* / *Frames per probe*), as PAN 2's already could.
  - **Run on the real models** on one RTX 5090: MiniMax H3 made clean text-to-video clips that followed the prompt's motion before any training, and learned a character from 16 clips plus 16 pictures by about step 200 while the motion held (about 1.5 s per step, 27.6 GB).
  - PAN 2 trained the same set at about 1.8 s per step (28.1 GB). Clip probes scored and rose on both. See [Training options](RulzTrainer-Training-options)
- **3.11.2:** **Fix: MiniMax-H3-Image and MiniMax H3 from MiniMax's full download** (model source *hf*). The first sample failed with "BFloat16 and Float"; it now renders. The Comfy-Org files most people use were not affected. Also tested: training on the smaller *w4a8* file works like the int8 file, with the same likeness. It still uses 22 GB once loaded, so it only saves download size.
- **3.11.1:** Documentation: a MiniMax-H3-Image LoRA trained at 1 megapixel holds up at the model's own sizes. Rendered at 1, 2 and 4 MP it shows the same person, with sharper skin and eyes at 4 MP and a likeness at least as high. A 6-step picture takes about 1.6 s at 1 MP and 6 s at 4 MP on one RTX 5090.
- **3.11.0:** **Clean-end share for MiniMax-H3-Image** (after Fizgig 9.6). This model trains only at its 6 fixed noise levels, so the clean-end share (`clean_share`) used to do nothing on it.
  - Now it sets the share of steps at the last level (0.232), where skin, eyes and fine detail are made, and spreads the rest evenly over the other five. The new *H3 Image 40* button fills in Fizgig's 40% (12% on each other level, against about 17% each without it).
  - Off by default. Tested once against the even split on a character LoRA: a tie.
  - **MiniMax-H3-Image has now run on the real model**: clean pictures from the first step, about 0.7 s per step on one RTX 5090 (28 of 31 GB), and ostris' training adapter loads.
- **3.10.0: PAN 2 samples and probes as video clips.**
  - Set *Frames per sample* (`sample_frames`) above 1 and each PAN 2 sample is a short text-to-video clip at 24 frames per second (49 frames are 2 seconds), so you see your LoRA in motion while it trains.
  - The clip is saved as an animated WebP next to its middle frame, and the Samples tab plays it. *Frames per probe* (`probe_frames`) does the same for likeness probes: the probe is a clip and its middle frame is scored.
  - On one RTX 5090 a 49-frame 480 x 704 sample at 30 steps takes about 30 seconds and the run peaked at 28.6 GB, so keep clips small. Other models still render stills. See [Training options](RulzTrainer-Training-options)
- **3.9.0:** **A run that runs out of memory is started again by itself** (after Fizgig 9.6).
  - When a run ends because the graphics card's or the computer's memory ran out, the WebUI starts it again before the next queued run: from its newest training state on the same settings first, and if it runs out again at about the same point, one step lighter (gradient checkpointing on, then no blocks keeping their activations, then more block swap).
  - At most 3 tries a run (*Out-of-memory retries* in Advanced, *Resume and training states*; 0 turns it off). Batch size, resolution and precision are never changed: when nothing lighter is left, the log says what to change.
  - The failed try's logs are kept as `train_oom1.log` and `console_oom1.log`. Not yet tried on a real out-of-memory failure.
- **3.8.0:** **New model: PAN 2** (IFM, 29B, experimental), a video model. Your pictures train as one-frame videos, which is how IFM's own trainer feeds images, and the LoRA is then used for video.
  - **Run on the real model** on one RTX 5090 in NVFP4: a 600-step run on 62 pictures of one character learned her by about step 400 while the scenes still followed the prompts, and the file loaded in a ComfyUI build with PAN 2 support (all 524 trained layers attached) and changed single frames and a 49-frame clip.
  - **Captions:** PAN 2 reads structured JSON captions only (a plain sentence gives an unreadable picture), so a plain caption is wrapped into that structure automatically; a caption that is already JSON is used as it is.
  - **Memory:** NVFP4 takes 20.5 GB while training with the whole model on the card, or 13.6 GB with `block_swap: 24`.
  - **Getting the model:** the 81 GB Hugging Face folder (`model_source: hf`), or single files you make once with the included `scripts/pan2/convert_pan2.py` (nobody publishes them); the same files run in ComfyUI.
  - Not run yet: int8, model split, likeness probes. Video clips cannot be used as training data. See [Models and memory](RulzTrainer-Models-and-memory) and [ComfyUI](RulzTrainer-ComfyUI)
- **3.7.1: Four things taken over from Fizgig's releases of 8 to 11 November 2026.**
  - **Loss watch:** a picture is only called *stuck* when it is an outlier of the dataset (above the median by 1.5 times the spread of the middle half of the pictures, `loss_watch_fence`), not just one of the harder ones, and the throttle stops at x0.25 instead of x0.125.
  - Late in a run few pictures still improve, so the old rule ended up throttling every hard picture; replayed on one real 40-picture log, 2 pictures were called stuck instead of 6.
  - This also fixes a crash: a picture that had been stuck for five epochs or more and then improved stopped the run with an `IndexError`.
  - **Training maps:** *Learned since the start* can be shown as a share of each part's own starting error, and as that share on one scale for every run; the *Trigger word* map is coloured from its quietest area up, so an evenly spread map no longer shows as one colour.
  - **Clean-end share:** a *Slide Muon* button for Fizgig's newer schedule, `11:7:40:8:3` (not measured here).
  - **Docs:** a Windows setting that makes training several times slower, why a MiniMax-H3-Image LoRA can look weaker in ComfyUI, and what Fizgig reports for that model. The release date of MiniMax-H3-Image is corrected to 3 November 2026.
- **3.7.0: MiniMax-H3-Image trains the way ai-toolkit trains it.**
  - ai-toolkit added the model on 10 November 2026, with a training adapter. Two things are taken over from it.
  - The **training adapter** is now on by default for MiniMax-H3-Image (`auto` downloads ostris' `minimax_h3_image_training_adapter_v1.safetensors`, 0.16 GB); before, none existed and a LoRA trained on the distilled model as it is.
  - And **reference timesteps** now train only at the 6 noise levels the model samples at, picked evenly, each through the output head made for it; before, they were drawn anywhere along the schedule, so a head also trained on noise levels its sampling step never sees.
  - Timestep shift, the sigma range, clean share and timestep buckets do not move these 6 levels, and the log warns when another timestep choice is set for this model. The wizard suggests both.
  - Still not run on the real model: the adapter's file layout is checked against the model's layers, nothing more. Edit training with reference images, which ai-toolkit supports, is not included.
  - See [Training options](RulzTrainer-Training-options#noise-levels-timestep-sampling).
- **3.6.2: A cuDNN attention failure no longer stops the run.**
  - On RTX 40 / 50 and B200 cards the trainer uses cuDNN's attention kernel because it is faster. That kernel can fail in the middle of a step (`Expected mha_graph.execute(...).is_good() to be true, but got false`, seen on MiniMax-H3).
  - The trainer now switches it off for the rest of the run, compiles the blocks again and trains the same step again with PyTorch's own kernel; the log says so. Set `attention_backend: torch` to skip the detour next time.
  - Only training steps are covered, not sample or probe renders. Compile cache files from older versions compile once more. Not yet tried on a real failing run.
- **3.6.1: The sweep chart is split up.** Instead of every line on one chart, the Region watch section now has a gap chart on top (per part, how many points further it has been learned on the training pictures than on the held-out photos, one line per part) and under it one chart per part with its training line and its held-out line. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **3.6.0: A chart of the region sweeps.**
  - The Monitor's Details view (Region watch section) draws every sweep of the run: per part of the picture, how much of its starting error is gone, the training pictures as solid lines and the held-out photos as dashed ones, with the held-out photos' best sweep marked.
  - Nothing to switch on; it appears with a run's second sweep. A run with sweeps but no region watch no longer shows an empty table. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **3.5.0: Run report.**
  - A summary picture and a longer PDF of a training run: the settings, the scores, the probe pictures through the run with the best checkpoint marked and the top-scoring picture of each row outlined, dataset examples, the training maps, every probe step and the log's warnings.
  - Switch on **Run report when training ends** (`run_report`), press **Make report** on the Previous Runs tab for an earlier run, or run `python -m rulztrainer.runreport output/<job>`.
  - Needs matplotlib (`pip install matplotlib` on an older install). See [Training options](RulzTrainer-Training-options#run-report).
- **3.4.1:** **Fix: runs sent from the Fleet were all refused** with "A setting is invalid: '>' not supported between instances of 'str' and 'float'". The Fleet sent the config in a form in which the instance read small numbers such as `1e-08` as text.
  - It now sends them correctly, and the trainer also accepts a number written as text in a config file (a hand-written `learning_rate: 1e-4`). Update the RulZ Trainer on your own computer; the instance needs no update.
- **3.4.0:** **The body score counts lost pictures** (`likeness_framing`, on by default). A full-body test picture that no longer shows a body now counts as zero in the body score, and one picture's score stops at the top of the scale.
  - Before, the last few pictures that still showed a body, or none, could set the best checkpoint: it happened in 8 of 9 test runs. Best checkpoints, early stop, the learning-rate control, race scores and the curriculum all follow the corrected score; the switch "Lost body renders count as zero" turns it off.
  - Replayed on recorded probes, not yet run in a training. See [Training options](RulzTrainer-Training-options#trigger-off-pass-and-probe-framing).
- **3.3.1:** **More measurements of the region settings** (text only).
  - Five more runs on a Qwen-Image 2.1 fine-tune: four seeds of plain training agree within about half a point on the sweeps; both fixed class weightings end worse than every seed and region steering no different; half the learning rate holds the held-out level and halves the gap; only one seed of four kept the full-body probe on its prompt; and in 8 of 9 runs the best checkpoint was set on a probe that had lost half its body pictures.
  - See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **3.3.0:** **New model: MiniMax-H3-Image** (MiniMax, 33B, experimental): text-to-image LoRAs for MiniMax's own image model, which renders in 6 steps with no guidance and is made for 4 to 20 megapixel pictures.
  - It trains from Comfy-Org's files (int8 21.0 GB; the 12.5 GB 4-bit `w4a8` file loads too, at int8's memory) with MiniMax H3's text encoder, so an H3 download is used again.
  - Two 16 GB cards (model split), one with block swap, or one 24 to 32 GB card. No training adapter exists for it yet, so a LoRA trains on the distilled model as it is. Text-to-image only, no edit training.
  - Not yet run on the real model: no sample and no training run so far (first run in 3.11.0). See [Models and memory](RulzTrainer-Models-and-memory).
- **3.2.0: Probe prompt presets and the prompt check.**
  - Preset probe prompts for character LoRAs with your trigger word filled in, and a check that counts how many probe pictures still show what their prompt asks for (full body, waist-up, headshot) compared with the untrained model.
  - Optional and experimental: hold back a best checkpoint from a probe that has drifted (`likeness_best_min_kept`) and drop a racer that leaves the prompt (`race_drop_drift`).
  - See [Training options](RulzTrainer-Training-options#probe-prompt-presets-and-the-prompt-check).
- **3.1.1:** **First real measurements of the region settings** (text only: README, wizard cards and tooltips now say what was measured).
  - On a Qwen-Image 2.1 fine-tune, sweeps with held-out photos showed where learning the person stopped (step 950 of 2000) and proved a steadier reading than the likeness probes; fixed class weights with the face at 3 memorised the training faces faster and did worse on unseen photos; region steering made no measurable difference; the bleed number told nothing with long captions.
  - See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **3.1.0: The fleet: several vast.ai instances from your own computer.**
  - A new **Fleet** tab (and `scripts/vast/rulz_fleet.py` on the command line) shows every instance's run on one page, keeps a queue whose next run goes to the first idle instance, can split a race over the instances, keeps every run on record after its instance is gone, downloads each kind of file by its own rule (logs, probes, samples, maps, best LoRA, every LoRA), and raises an event when a number goes above or below a value you set.
  - See [Cloud and remote](RulzTrainer-Cloud-and-remote#several-instances-at-once-the-fleet-310)
- **3.0.0: A new look and layout.**
  - The tabs sit in three groups on one row, and a **run strip** under them shows the state, job, step, progress and time left on every tab; the browser tab's title carries the progress too.
  - The **Monitor** shows one view at a time (*Overview*, *Images*, *Details*, *Log & files*) instead of one long page, with disk and memory beside the GPUs and a race's probe images side by side.
  - Text and form fields are larger, and red is kept for the main action: other buttons are plain text with a red icon. *Start training*, *Stop* and *Kill* are greyed out when they do not apply.
  - **Disk space:** a chip at the top right shows the free space of the drive with your runs and models, amber under 15 GB and red under 5 GB, with a warning on the Monitor. **vast.ai:** on an instance the Monitor's *Queue* section has *Stop this vast.ai instance when the runs are done* and *Stop the instance now* (see [Cloud and remote](RulzTrainer-Cloud-and-remote)); the stop request has not been run on a real instance yet.

</details>

<details><summary>Versions 2.40 to 2.53</summary>

- **2.53.0:** **Region steering: a per-picture rule for the person** (`region_steer_subject_ahead`, off by default, never run in a real training). With sweeps of the training pictures on, a single picture's face, hair or skin is turned down when it is learned far ahead of the other pictures', so one photo is not memorised ahead of the rest. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **2.52.0:** **Trigger-off pass for training maps** (`training_maps_trigger_off`): maps each picture with the trigger word removed and reports the bleed, how much the LoRA acts without its trigger word.
  - **Probe framing:** the log now counts full-body test pictures that show no body, and `likeness_curriculum_framing` lets the curriculum react to it. Both off by default; never run in a real training.
  - See [Training options](RulzTrainer-Training-options#trigger-off-pass-and-probe-framing).
- **2.51.0:** **Region sweeps and held-out photos** (experimental, off by default, never run in a real training). A sweep re-reads pictures at fixed noise, a cleaner reading than the region watch's.
  - `holdout_images` keeps a few photos out of training and sweeps them, to show what was learned of the person and not of the photos; it can keep a checkpoint at the best held-out score and stop on it.
  - Region steering can read the sweeps, and can turn down a part that is memorised on the training pictures. See [Training options](RulzTrainer-Training-options#region-sweeps-and-held-out-photos).
- **2.50.0:** **Region class weights and region steering** (experimental, off by default, never run in a real training). `region_class_weights` gives the face, hair, skin, clothes and background each a fixed loss weight.
  - `region_steer` moves those weights by itself once an epoch, by rules you switch on one by one: a cap on how far the background and clothes may be learned compared with the person, a per-picture rule for pictures whose background runs ahead, an optional boost for a lagging face, hair or skin, and an optional pull of the background towards the base model.
  - See [Training options](RulzTrainer-Training-options#region-class-weights-and-region-steering).
- **2.49.0:** **Region watch** (`region_watch`, observe only, off by default): once an epoch, how much of the face, hair, skin, clothes and background has been learned, and per picture whether its background or clothes are being learned faster than its subject.
  - Read from the training steps themselves, so no added training time. New and not yet run in a real training. See [Training options](RulzTrainer-Training-options#region-watch).
- **2.48.0:** **Wizard: lr 5e-5 for OFT on Qwen-Image 2.1** (it suggested the generic 1e-4, which overtrained OFT there with AdamW 8-bit and Muon). The optimizer card's notes now give the Qwen-Image 2.1 results: Keel led, Muon tied AdamW 8-bit. Default optimizer, adapter and identity preset unchanged. See [Training options](RulzTrainer-Training-options).
- **2.47.4:** **OFT on Qwen-Image 2.1 at half the learning rate** (docs only, one run): AdamW 8-bit + OFT at 5e-5 held the face, came second to Keel on likeness, and was the only run that kept the full-body framing of the body test picture. Use about half Krea 2's rate for OFT on Qwen-Image 2.1. See [Training options](RulzTrainer-Training-options).
- **2.47.3:** **Optimizer and OFT results on Qwen-Image 2.1** (docs only, one run each, rank-32 LoRA, 2000 steps): Keel led AdamW 8-bit and Muon by 12-15 points with the best FaceNet face score; Muon tied AdamW 8-bit at twice the time per step; OFT overtrained at lr 1e-4 with both AdamW 8-bit and Muon. Every run lost the full-body framing of the body test picture. See [Training options](RulzTrainer-Training-options).
- **2.47.2: Training maps measured on Qwen-Image 2.1 too:** about 2.5 s per capture, about 9% of training time at one capture per epoch, no extra memory, no recompiles. With long captions the *Trigger word* map is diffuse and weaker, so compare it within a run, not across caption lengths or models. Both measured runs made 34 captures (2.47.1 said 35). See [Training options](RulzTrainer-Training-options).
- **2.47.1:** **Training maps measured on a real run** (Krea 2, RTX 5090, 2000 steps): about 2.2 s per capture, about 6% of training time at one capture per epoch, no extra memory, no recompiles with `torch.compile` on. `rulz_remote.py pull --what maps` fetches a cloud run's maps. See [Training options](RulzTrainer-Training-options).
- **2.47.0:** **Training maps** (`training_maps`, experimental, after Fizgig's): a few fixed training pictures are checked before training, once an epoch (or every `training_maps_every` steps) and at the last step, always with the same noise, so only the LoRA changes between checks.
  - A new **Training maps** tab lays four maps over each picture and plays them through the run: *Learned since the start*, *Not learned yet*, *Where the LoRA acts* (LoRA on minus off) and *Trigger word* (where the trigger word gets attention).
  - The checks only watch: no gradients, the random state put back, and if one fails the maps switch off while training carries on. Not run in a real training yet, so capture time and VRAM are unmeasured.
  - See [Training options](RulzTrainer-Training-options).
- **2.46.0: From a review of OneTrainer's last year.**
  - Hidden files and folders in a dataset (names starting with ".", like a NAS's thumbnail folders) no longer train. `rulz_remote.py push` leaves a dataset's hidden cache behind (`--with-cache` sends it).
  - Model downloads use at most 8 connections instead of up to 64. The installers pick a PyTorch build your NVIDIA driver can run. The log ends each run with its peak RAM.
  - **Scaled OFT learning rate** (`oft_scaled_lr`, experimental) makes every OFT block size step about as far as a block of 32.
  - **Three experimental features never run in a real training yet:** `optimizer: normuon` (Muon with each row's step evened out), *Compile with block swap* (`block_swap_compile`) and *Activation offloading* (`activation_offload`, checkpointed blocks' inputs wait in RAM).
  - Race or measure them before relying on them. See [Training options](RulzTrainer-Training-options) and [Models and memory](RulzTrainer-Models-and-memory).
- **2.45.0:** **Muon optimizer** (`optimizer: muon`, experimental): steps each weight matrix as a whole, evening out the update across all its directions, at AdamW's learning rates; LoRA+, the schedule and the per-image rate work as with AdamW.
  - Fizgig's default for picture LoRAs since November; not raced here yet, so the Wizard still recommends AdamW 8-bit.
  - **Transparent pictures** (cut-out PNGs) are now laid on white for training and scoring, instead of on whatever colour hid under the transparent pixels (often black); their latents are encoded again once.
  - **No telemetry:** onnxruntime's and Hugging Face's usage reporting are switched off. See [Training options](RulzTrainer-Training-options).
- **2.44.1: Bug fixes from an audit:**
  - fine-tune extractions and race saves in the *folded* and *comfy_ab* layouts (FLUX Klein's and H3's defaults) no longer crash. Post-hoc EMA keeps its checkpoints' file layout and strength.
  - A LoKr the trainer reads back (seed soup, extra LoRAs) with both factors split is no longer too weak. A model download that stopped partway is resumed instead of loaded with files missing.
  - Saving from the WebUI no longer resets the settings that have no box on the form (weight decay, LoRA dropout, Hull, folders), and a config with a per-dataset trigger, class or kind starts again.
  - A misspelled scheduler, timestep sampling or loss weighting, or a batch size, accumulation or caption dropout out of range, is refused at start. Two WebUIs on one install no longer start two runs on one GPU.
  - Keel recovers cleanly from a left-out step. Weighted datasets give each picture its share. Changing region weights rebuilds the region maps (old caches rebuild once). The spreadsheet's smoothed columns no longer start at 0, and the body-shape scores no longer rate your own photos too high with only three references.
  - The dataset scan is much faster on large photos. See [Troubleshooting](RulzTrainer-Troubleshooting).
- **2.44.0:** **New model: P-H3-Image** (PrunaAI, 33B, experimental): text-to-image LoRAs for PrunaAI's 8-step, no-guidance image version of MiniMax H3, from PrunaAI's ComfyUI files (int8 21.2 GB), with ostris' P-H3-Image training adapter on by default (the one ai-toolkit uses).
  - Two 16 GB cards (model split) or one with block swap. Text-to-image only, no edit training. Not yet tried in a real training run. See [Models and memory](RulzTrainer-Models-and-memory).
- **2.43.0: Wizard recommends OFT for a person on Krea 2:** you choose whether to use it, and the Wizard still starts on a LoRA, because OFT files load in ComfyUI but not diffusers. With OFT chosen on Krea 2 it no longer recommends LoRA Isolation. The identity preset does not change. OFT has not been tested with the identity recipe, so check the pictures and the copy score. See [Training options](RulzTrainer-Training-options).
- **2.42.2: Experimental settings tested:**
  - the settings tips now say what each experimental setting did to face and body likeness on one small Krea 2 set. OFT is the one confirmed gain; direct identity loss, even noise coverage and band loss at 1e-4 looked worse, and most others tied a plain run.
  - No defaults change. See the [results](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/docs/experimental-test-results.md). `scripts/vast/rulz_remote.py pull` also works again.
- **2.42.1: Coming back to the page no longer reloads it:** switching to another tab or app used to reload the WebUI almost every time. The page now stays as you left it for up to an hour away and catches up when you return. A tab your browser discards to save memory (Chrome's Memory Saver) can still reload.
- **2.42.0: Near-duplicate photo warning:**
  - before training, unless the copy check is off, the trainer compares your training photos with each other and names any two that are nearly the same picture, in the log and on the Monitor.
  - Such a pair is trained about twice as often as one photo and is the likeliest to be memorised. It only warns: remove one photo of the pair and start again. At the default *auto* setting, a run with two or more photos now downloads the copy detector (about 99 MB, once).
- **2.41.1: FLUX.2 Klein 9B previews are faster:** Base now samples with a turbo LoRA by default (vafipas663's, a 1.2 GB download), at strength 1, 4 steps and CFG 1. Its author reports static noise above strength 0.5, so lower *Turbo LoRA strength* if previews come out noisy. Not yet tried on real weights. Your trained LoRA is not affected.
- **2.41.0:** New model: **FLUX.2 Klein 9B** (Black Forest Labs, 9B; non-commercial license, gated on Hugging Face), for text-to-image LoRAs. Pick *FLUX-2-Klein-9B-Base* to train; the 4-step distilled Klein works for previews. It passes its checks against diffusers and the real model file, but has not had a real training run yet. FLUX.2 dev and Klein 4B are not supported.
- **2.40.2: Hull test results:** four runs each of Hull and AdamW 8-bit on one fictional character tied, and identical runs differed by up to 10 points. Hull's development is paused, and it stays an experimental option. Training itself is unchanged.
- **2.40.1: Hull body agreement check:** a new script, `scripts/hull_agreement.py`, measures whether body, face and background gradients agree across steps. On one fictional character, the body agreed no better than the rest, so *Hull body regions* stays off. Training itself is unchanged.
- **2.40.0: Hull body regions, off by default:** `hull_regions: parts` is the first of Hull's body mechanisms. It finds the body in each photo and pushes the update harder there. In two races it did not improve the body, so leave it off unless you are testing it. See [Training options](RulzTrainer-Training-options). A race configuration that turns it on now gets the region maps it needs.

</details>

<details><summary>Versions 2.14 to 2.39</summary>

- **2.39.1: Settings tips from real tests:**
  - the tips for Keel and Hull now give recommendations from real test results. For Keel, use one learning rate for every layer and plan on more than 1000 steps; *Max lr* at 1e-3, 5e-4 and 3e-4 tied.
  - *Hull step* now suggests 0.0002 as a starting value. *Seeds per probe* and *Copy check* explain how to read a close race, and the Keel settings without results say so. A new page, `docs/keel-test-results.md`, lists what has been measured.
  - No settings or defaults changed.
- **2.39.0: The Train page keeps your settings:** every setting and the *Advanced* switch now survive a reload or a restart, and *Reset* puts the defaults back. **Download and Upload** in the *Job* section move a config file to and from the device your browser runs on. Fixed: picking `fp8 scaled` as a download format blanked it, and the *Previous Runs* page could miss a change made in the same instant as the one before.
- **2.38.2: Starting a run on a vast.ai instance:** `rulz_remote.py start --config FILE` works with a config of any size; before, a config of about 6 KB or more could crash it on Windows when Git's ssh was first on PATH. `start` and `start --dry-run` now run the trainer's full settings check, so a config training would refuse is refused before anything is queued. A start takes a few seconds longer for this.
- **2.38.1: Race fixes:**
  - if a parallel race ran out of memory during prior preservation, its retry could train with the LoRA switched off, which could distort the result. This is fixed. Each race configuration now counts its own skipped steps, and a race's winner training on alone stops after 25 in a row, like any run.
  - `install.bat` now carries on with the core packages if an optional one fails to install, as `install.sh` does.
- **2.38.0: Work on a vast.ai instance from your own computer:**
  - `scripts/vast/rulz_remote.py` reaches an instance's runs, logs and probes over ssh, fetches their files, and starts and stops runs through the WebUI's queue, for you or for an AI assistant such as Claude Code.
  - See [Cloud and remote](RulzTrainer-Cloud-and-remote). The training queue also keeps a run added from outside at the moment another one starts; it could be lost before.
- **2.37.0: Long runs keep their work:**
  - a step with broken (NaN or infinite) gradients is left out instead of ruining the LoRA. A run that fails saves its LoRA and a training state first, and a failed sample or probe no longer ends training.
  - Resuming keeps the best score, patience and likeness scale, and a worse probe can no longer replace the best file. A picture replaced in place is encoded again. LoRAs, states and caches are written whole, so a crash cannot tear them.
  - **Save training state is now on by default and keeps 1 state**, so runs use more disk, and every dataset encodes once more on its next run.
- **2.36.4: Hull fix, do not train Hull on 2.36.2 or 2.36.3:** those versions could save and probe a broken LoRA, with wrong subjects or abstract noise, while the loss looked normal. The factor rebalance ran away on a layer smaller than the LoRA's rank (Krea 2's `text_fusion.projector`), in the weight average only. Hull now skips such layers. Checked on 210-step real runs, not yet on a full-length run.
- **2.36.3: Hull momentum:** Hull's momentum is now always fp32, because the rebalance multiplies bf16 rounding error. This did not fix the broken probes it was released for: see 2.36.4. A saved `hull_state_dtype: bf16` is ignored with a warning. It uses about 170 MB more memory.
- **2.36.2: Hull factor balance:** Hull now rebalances `lora_down` and `lora_up` every 10 steps. In the first real run `lora_down` grew to 1e5 against `lora_up` at 0.04, so the saved LoRA lost up to all of a layer's change to bf16 rounding. This removes that precision damage but barely changes what Hull learns, so it may not stop instability late in a long run. Not yet tested on a real training run.
- **2.36.1: Hull fix:** the *Hull step* field could not be seen, so a run with `optimizer: hull` from the WebUI stopped asking for `hull_rho`. It now shows on the Train tab, under Optimization, when hull is selected.
- **2.36.0: Hull optimizer, base rule:**
  - `optimizer: hull` is a first, experimental build of the optimizer planned in `docs/hull-optimizer.md`, for plain LoRAs. It takes evenly sized steps on each layer, set by the new *Hull step* field, which has no default or recommended value yet.
  - Only the base rule exists: none of the body mechanisms do, it has not trained a real model or been raced, and nothing shows it beats AdamW. Settings it can't work with are refused when the run starts.
  - See [Training options](RulzTrainer-Training-options).
- **2.35.2: Hull optimizer design:**
  - `docs/hull-optimizer.md` plans a new optimizer written from scratch for body identity (build, proportions, structure, skin tone and detail, marks) with the face no worse: its update rule, region gains on body skin and the silhouette, a face guard, a skin path, the judges, validation on synthetic characters and consenting volunteers, and a staged build order.
  - Design only: nothing in the trainer changes.
- **2.35.1: Race fix:**
  - in a race decided at the end (*drop the lowest each round* off, or patience drops), the last configuration racing now keeps its best checkpoints in its own `<job>_<name>_best.safetensors`.
  - Before, it saved them as `<job>_best.safetensors`, and when another configuration won, the winner's best was copied over that file, so the last racer's best after it raced alone was lost.
  - `<job>_best.safetensors` is now written once, from the winner's file, when the race is decided.
- **2.35.0: Anchored body score and Score sample folders:**
  - a new *Body score* option, *anchored (SigLIP 2 + DINOv2)*, measures how far the body has moved from the base model's people toward your body references: 0 = the step-0 probe's base-model renders (8 seeds), 100 = the references' mean, on a straight scale.
  - It takes the photographic look (colour grade, exposure, sharpness) out first, and on a five-run test it told trained samples from the base model's in 96% of pairs, where the default *appearance* managed 80%.
  - *appearance* stays the default until it is tested on more characters.
  - **Score sample folders** on Previous Runs compares finished runs from any trainer (ai-toolkit, Fizgig, OneTrainer, this one) on face, gold face and anchored body, from folders of their sample pictures and a folder of base-model renders, into one spreadsheet with charts.
- **2.34.0: Image downloads:** *Probe images (.zip)* and *Sample images (.zip)* sit beside *All LoRAs (.zip)* and *Logs and settings (.zip)* on the Monitor (*Log and saved files*) and Previous Runs (*Saved files*): every probe or sample image of the run (every step, and each configuration of a race) in one archive, as the job folder's `probes/` and `samples/` hold them.
- **2.33.0: ComfyUI likeness nodes score the gold face:**
  - the *Likeness References* node can load the held-out FaceNet face recognizer the trainer's probes use (*gold_face*, on by default), and *Likeness Score* reports a gold face score on its own scale next to ArcFace's.
  - *overall_face* picks which face counts in the overall score: *gold* as the trainer does when its gold scorer is on, *arcface*, or *auto* (follows the trainer run, else ArcFace).
  - The details and the spreadsheet show both overalls, and the help text describes the current scale (a typical reference reads about 64).
- **2.32.0: Easier-to-read Previous Runs:**
  - the likeness charts have one legend entry per run (a click hides all of its lines) and the tooltip names each line.
  - **Probe images** are grouped by test picture (*Face probe 1*, *Face probe 2*...) with every ticked run side by side in a square grid, scored face / body / combined; the full-size viewer's arrows step through them, and the tick-to-compare box sits in each image's corner.
  - On a phone the table keeps the run, steps, adapter, combined and best scores, the images sit two across, and *Compare* puts the two images one above the other.
- **2.31.0: Easier-to-read Monitor:**
  - likeness comes first (race, probes, sample images, identity similarity, then the loss charts).
  - Probe and sample images sit in a square grid, one training step at a time, with a step picker and *Newest*; each has a short title and its scores, and in a race the configurations sit side by side under a heading per prompt or probe image.
  - The full-size viewer has previous/next arrows (and the arrow keys). Scores show as labelled chips, chart legends wrap and fit the browser width, and Identity similarity has bold average lines.
  - On a phone the tiles and images sit two across, charts grow taller instead of squeezing, and the bottom bar fits on one row.
- **2.30.0: Simpler Wizard:**
  - six pages for a character / person LoRA (Start, Model, Photos, Training, Samples & probes, Extras & start) defaulting to rank/alpha 32, AdamW 8-bit and a learning rate of 1e-4.
  - An **Advanced** switch on the first page, shared with a new one on the Train tab, shows every setting; with it off the Train tab hides the advanced panels, experimental rows and tool sections (an experiment that is on stays visible).
  - The last page asks whether to use experimental settings: each one has a badge for how well it is tested and a *What is this?* button with what testing found. The race is set up there too.
- **2.29.0: Tidier downloads:**
  - the Monitor's *Log and saved files* has one *LoRA file* dropdown and a *Download* button instead of a button per checkpoint, plus **All LoRAs (.zip)** and **Logs and settings (.zip)** archives.
  - **Previous Runs** has the same downloads under *Saved files* while the run's job folder still holds it. During a race the likeness chart has Combined / Face / Body chips that hide that line for every configuration, and the Loss and Gradient norm charts fold away like the other sections.
- **2.28.0: A tidier Train tab:** the list on the left now shows one settings section at a time (grouped into Basics, Likeness and Tools, with a *Section* dropdown on a phone), and every setting's explanation sits beside it instead of in a hover tooltip; click a long one to read all of it. The job name, output folder, seed, identity preset and config *Save* / *Load* are the first section, **Job**.
- **2.27.0:** **MOSS-Image Base previews use the SFT LoRA** (Kijai's, downloaded automatically), so samples show SFT's look; the new **Sampling LoRA** setting (auto / none / a LoRA file) turns it off or swaps it.
  - Fixed: after training Krea 2 and switching to MOSS-Image, the hidden "Preview with Krea 2 Turbo" model stayed set, so MOSS's turbo LoRA was skipped. Switching models now clears the other model's sampling files, and **Start** refuses a run that still names them.
- **2.26.0:** From musubi-tuner: the Monitor's new **Gradient norm** chart shows how hard each step pushes, with the clip limit and how many recent steps were clipped. **Timestep buckets** spread each round of steps evenly over the noise levels instead of leaving it to chance (off by default). **Post-hoc EMA** on the Train tab blends a finished run's saved checkpoints into one smoothed LoRA.
- **2.25.0:** From AI-Toolkit: **faster text caching**, encoding up to 16 captions per pass instead of one at a time, with the same features for every caption (all seven models). New experimental **Loss type: band**, which drops the fine detail the noise has buried at each step; plain mse stays the default, and band can be raced against it.
- **2.24.0:** MOSS-Image's **Slide** clean-end schedule follows Fizgig's new default, `60:7:30:8:3` (about 5 points more likeness in Fizgig's test): after the slide the higher share, with every Nth epoch at the lower one at half the learning rate; full fine-tunes count rotations and get **Slide FT** (`11:4:30:8:2`).
  - **Start** now warns about images with no caption, captions that already hold the trigger word, and a learning rate far outside the usual range, with *Start anyway*.
- **2.23.1:** **Compile cache files name the Python version and operating system** (they end in `-linux.bin` or `-windows.bin`): a file made on Windows loaded on Linux without an error but saved no time. When no file matches, the log names the files it found.
- **2.23.0:** **Keel (face + body)** (`optimizer: keel_fb`): Keel with the body treated as the face's equal. Each photo's vote counts by the size of its gradient, the token gain gets a body share (**Body weight**), and a `subject` band-weight preset joins `identity`. Plain `keel` is unchanged. See [Training options](RulzTrainer-Training-options).
- **2.22.0:** **Keel optimizer** (`optimizer: keel`): Automagic 4 built for character LoRAs, with a gauge preconditioner, a cautious mask, noise bands, a cross-photo consensus gate, a probe-gated lookahead and a face-token gain. With every switch off it is Automagic 4. Not yet measured against AdamW 8-bit, so race it. See [Training options](RulzTrainer-Training-options).
- **2.21.0:** **cuDNN attention on RTX 40 (Ada) cards too** (5 to 9% faster per step on Qwen-Image 2.1). The quantized layers' backward (`int8_backward`, `nvfp4_backward`) is a race key, so the faster FP4 backward can be raced against bf16 on likeness.
  - **Compile cache** (`compile_cache: auto`) keeps the compiled kernels in `models/.rulz_compile`, so a new machine with the same GPU gets to its first steps faster (82 s to 32 s in one test).
- **2.20.0:** **Probes on the second GPU** (`probe_async`, *Render probes on the second GPU*): the likeness probes render on the idle second GPU while training goes on (10 to 24% faster in two tests). Off by default; not in a race, a fine-tune or with two-GPU training. See [Training options](RulzTrainer-Training-options).
- **2.19.0:** **Copy check** (`copy_check`): the SSCD copy detector compares pictures with your training photos. Self-training leaves out a picture that copies a photo, and each probe logs its closest photo. See [Character LoRAs](RulzTrainer-Character-LoRAs).
- **2.18.0:** **Gold face scorer** (`face_gold`, *auto*): FaceNet, a second face recognizer that nothing trains on, scores the probes too. In a run that trains against ArcFace (the reward stage, the identity loss, identity alignment) it picks the best checkpoint, the early stop and the race, so the run cannot win by pleasing its own judge. See [Character LoRAs](RulzTrainer-Character-LoRAs).
- **2.17.0:** **Probe noise check** (Train tab, *Probe noise check*): renders the base model and finished LoRAs on the same 16 seeds to measure how much of a probe score is the seeds' luck, and suggests a noise band. Every probe keeps each seed's own score, and a race can drop its lowest only when the probe seeds agree (`race_drop_confidence`). See [Character LoRAs](RulzTrainer-Character-LoRAs).
- **2.16.0:** Three new models: **FLUX 3 Klein** (Black Forest Labs, 5.5B; one 16 GB card in bf16 or int8), **Ideogram 4** (9.3B; JSON captions, non-commercial license) and **MiniMax H3** (33B video model, experimental: image LoRAs trained as one-frame videos, two 16 GB cards or block swap). FLUX 3 Klein and Ideogram 4 first shipped in 2.15.1. None has been through a real training run yet.
- **2.15.1:** **FLUX 3 Klein** and **Ideogram 4** first shipped (see 2.16.0). **No turbo LoRA on top of a Turbo model:** when you train or sample on a distilled model (Krea 2 Turbo, Qwen-Image 2.1 Turbo, a "turbo" file), *auto* adds no turbo LoRA, so previews match how the LoRA is used.
- **2.15.0:** **Automagic 4** (`optimizer: automagic4`), ported from ai-toolkit with its runaway learning rate fixed: the rate no longer climbs on gradient noise, the most sensitive weights take smaller steps, and a full fine-tune's step no longer needs gigabytes of scratch memory. See [Training options](RulzTrainer-Training-options).
- **2.14.0:** Preview pictures need 1–2 GB less graphics memory and decode about 40% faster (MOSS-Image, FIBO and Krea 2); the text encoders load without their unused vision part (about 0.8 GB less); turbo-LoRA previews render faster; the two-GPU split works for FIBO and MOSS-Image; body scoring uses half the memory; a retry after running out of memory trains the same images.

</details>
