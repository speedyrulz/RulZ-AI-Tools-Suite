# Caption on vast.ai

**Server ▸ Caption on vast.ai…** rents a GPU on [vast.ai](https://vast.ai), has it download an uncensored vision
model from Hugging Face, uploads your images, captions them there and brings the captions back. They are written next
to the images exactly as in a local run: the same prefix, suffix, [placeholders](Training-Captioner-Prompts#placeholders-1110), caption check and "kept your edit"
rules, and the whole run is one undo step and has a [restore point](Training-Captioner-Using-the-Grid#restore-points-and-run-review-290). At the end the instance is destroyed or stopped, as you chose before renting.

> **This costs money.** You pay vast.ai while the instance runs, and for its disk while it is stopped. Destroy a stopped
> instance when you no longer need it.

**Tested live with the 16 GB model only.** The 24-96 GB models, multi-GPU instances, **Stop when finished** and recovery
after a restart have not been run live yet: try a few images first.

<details>
<summary>What was tested</summary>

- A full run (one RTX A4000, 10 images) rented, installed llama.cpp `b12407` (the Linux CUDA 12.8 release packages, no
  checksum pinned), downloaded the model, captioned every image, wrote the captions and destroyed the instance in about
  8 minutes.
- The instance's own stop request (the safety stop) was also checked on a real instance.
- Placeholders are filled per image: each image is sent its own prompt, and the prefix and suffix are filled when its
  caption is written (also when the captions are downloaded after a restart).

</details>

What you need:
- A vast.ai API key: pasted in the dialog (**Save key** keeps it in Settings, shown masked), or `VAST_API_KEY`,
  or the key `vastai set api-key` saved.
- Your SSH key added to your vast.ai account; the app uses the system `ssh` and `scp` (Windows' OpenSSH), and
  says so before renting when they are missing.
- A Hugging Face token only for a custom model that needs one. It is saved in `settings.json`, used to look up the
  model's size on Hugging Face, and passed to the instance in its environment.

| In the dialog | Default | Notes |
| --- | --- | --- |
| Images | | All shown, or the selected ones. *Skip images that already have a caption* applies as for **Caption All**. Video clips are left out and counted |
| Model | | One per VRAM size (below), or a custom one |
| Parallel requests | 4 | 2 for the models above 48 GB and for a custom model |
| Context per request | 4096 | |
| Hour cap | 6 | 1 to 72 hours |
| When finished | Destroy | Or stop |

**Search offers** lists only offers that can hold the whole model on GPU, cheapest first (at the same price one GPU
before several), with an estimated cost. Each row shows the GPU, count, VRAM, $/h, location, reliability, download speed
and the estimated cost. **Rent and caption** shows the GPU, $/h, the hour cap and the estimate once more before anything
is rented.

<details>
<summary>Which offers are listed</summary>

| Must have | Why |
| --- | --- |
| Verified and rentable machine, reliability 95% or more | |
| An x64 CPU (since 1.9.1) | The llama.cpp build it installs does not run on ARM hosts such as GH200 |
| Download speed of 500 Mbps or more | The model is 10 to 86 GB |
| CUDA 12.8 or newer | For the llama.cpp build |
| Traffic at $0.02/GB or less | The download is billed |
| Not in China | Hugging Face is blocked there |

</details>

| Recommended for | Model (Hugging Face) | File | Size |
| --- | --- | --- | --- |
| 16 GB | llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF | Q8_0 + mmproj BF16 | 9.5 + 0.9 GB |
| 24 GB | mradermacher/Huihui-Qwen3.6-27B-abliterated-GGUF | Q4_K_M + mmproj f16 | 16.5 + 0.9 GB |
| 32 GB | the same | Q6_K | 22.1 + 0.9 GB |
| 48 GB | the same | Q8_0 | 28.6 + 0.9 GB |
| 72 GB | llmfan46/Qwen3.5-122B-A10B-Uncensored-Heretic-Native-MTP-Preserved-GGUF | Q3_K_S + mmproj BF16 | 60.0 + 0.9 GB |
| 80 GB | the same | Q3_K_L | 70.0 + 0.9 GB |
| 96 GB | the same | Q4_K_M | 85.3 + 0.9 GB |

A custom model takes a repo, a model file and an mmproj file; their sizes are looked up on Hugging Face before
anything is rented.

## Favorite and ignored machines (1.9.0)

Mark a vast.ai machine as a favorite or ignore it. The lists are shared with every RulZ app that rents on vast.ai.

- **Favorite:** the star on an offer lists that machine first in later searches. **Ignore** hides it from every later search. Both take an optional note, such as "slow download".
- **Show hidden machines:** "N ignored · Show" brings the hidden ones back, with **Un-ignore** on each.
- **While a run is open:** **Favorite** and **Ignore this machine** (also in the **Server** menu) mark the machine you rented. They never stop the run.
- **What is marked:** the machine (vast.ai's machine id), not the single offer. A machine is on one list only.
- **See and edit the lists:** Settings, **vast.ai machines**, lists both.
- **Shared file:** the lists live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`. If the file cannot be read, nothing is hidden or listed first, and the app says so.

## How the VRAM fit works

Only offers that hold the whole model on GPU are listed; the app checks each GPU, not the total. If a layer ends up on
the CPU after all, the run fails instead of running slowly.

<details>
<summary>The calculation</summary>

- Offers with 1 to 4 GPUs of one kind are considered. llama.cpp spreads a model over several GPUs by whole layers
  (`--split-mode layer`).
- The vision projector, the context (KV cache) and the working buffers sit on the first GPU.
- Every GPU needs its share of the model (plus 6% because layers don't divide evenly) and 0.8 GB.
- The first one also needs the mmproj, the context for all parallel requests and 2 GB more.
- That has to fit in 97% of the card. So 60 GB on 3x24 GB does not fit, even though 72 GB is more than 60, and 85.3 GB
  on one 96 GB card does.
- More parallel requests or a longer context need more room.
- The server is started with every layer on the GPU, and its log is checked for layers on the CPU.

</details>

## Destroy or stop when finished

- **Destroy when finished** (the default): the instance and its disk are deleted and billing ends. The app destroys
  it only after every uploaded image has its result on this PC; if any is missing, it stops the instance instead
  and says so, so nothing is lost. (A run that failed before it captioned anything is destroyed: there is
  nothing on it to keep.)
- **Stop when finished**: the GPU billing ends, but a stopped instance keeps billing for its disk, and may not start
  again if its GPU gets rented by someone else. Destroy it on vast.ai when you no longer need it.
- **Stop** during the run asks whether to destroy or stop the instance now.

## Safety stop and hour cap

The instance stops itself when the hour cap passes (6 h by default), or 30 minutes after captioning ended without
contact from the app. That ends the GPU billing; **a stopped instance keeps billing for its disk until you destroy it**.

<details>
<summary>How the safety stop works</summary>

The instance watches itself: it stops itself (the disk, with the captions, is kept) when the hour cap (6 h by
default, set before renting, counted by the instance's own clock from its start) passes, or 30 minutes after
captioning ended (finished or failed) without contact from the app, or 30 minutes after it started if the app
never uploaded the images. Captioning goes on when the app closes or your PC goes offline.

**Before anything of yours is uploaded:**

- The first thing the instance does is check, a few times over about three minutes, that it can stop itself with its own
  vast.ai key (`CONTAINER_API_KEY`). If it can't, it asks vast.ai to stop it right away and doesn't go on.
- Only when the app sees that watchdog running does it start the setup (llama.cpp and the model download) and upload the
  images.
- Until then a small helper on this PC destroys the instance if the app closes or crashes: nothing of yours is on it
  yet. The app goes on only after that helper has confirmed it is watching, and later that it has stood down. If either
  answer doesn't come, the instance is destroyed and nothing is uploaded.
- The few seconds between the rental and the helper's start are covered by the run record only: if the app dies exactly
  then, **Server ▸ vast.ai runs…** finds the instance by its label at the next start.
- A model download that stalls is ended after a minute and goes on where it was.

**Destroying** happens only when every uploaded image has a good caption on this PC and the window has written (or
deliberately kept) each one. Images that got an error instead of a caption are listed in the log, and the
instance is then stopped, not destroyed, so the run stays open until you decide. The same goes for a caption the
app could not write (a read-only or locked caption file): it is offered again by **Server ▸ vast.ai runs…**.

</details>

## Recovery

When the app starts with an open run (or from **Server ▸ vast.ai runs…**) it offers:

- **Download remaining captions now** (starts the instance if it was stopped and still has captions to fetch)
- **Destroy** it
- **Leave it**, which goes on to the next open run; **Leave all** stops asking

<details>
<summary>Details of a recovery</summary>

- Open runs are kept in `%APPDATA%\RulzCaptioner\vast_runs.json`, written before the rental is made. A run another open
  window of the app is using is not offered; the log says so.
- Captions that arrive this way are written only where the caption file is still as it was when the run started.
  Changed ones are kept and listed in the log, and so are captions whose text in the window was changed but not saved
  yet. Images no longer in the list are still written by path when their caption file is unchanged, and listed in the
  log.
- Each caption the window has handled is noted (`vast_runs\<run>\applied.txt`), so a later recovery never writes it
  twice.
- An instance restarted this way stops itself again 2 hours after it started, or 30 minutes after the last contact.
- A run whose rental answer was unclear stays listed with its label until the instance is found with **Look for it
  again**. **Forget this run** removes it, after you have checked the vast.ai console for that label yourself.

</details>

## Costs

What you pay vast.ai:

- the offer's $/h (the GPU plus the disk the app asks for: model + mmproj + twice the upload + 20 GB) for as long as the
  instance runs
- traffic, billed per GB (offers over $0.02/GB are not listed), mostly the model download
- the disk of a stopped instance until it is destroyed

The estimate in the list is rough: download and load time from the offer's speed, plus a seconds-per-image figure per
model.

New in 1.8.0. Back to [Rulz Training Captioner](Training-Captioner).
