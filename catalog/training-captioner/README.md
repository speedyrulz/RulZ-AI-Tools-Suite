# Rulz Training Captioner

Windows desktop app for captioning image datasets with a local vision LLM.

| Dark | Light |
| --- | --- |
| ![Caption grid, dark theme](docs/screenshots/01-main-dark.png) | ![Caption grid, light theme](docs/screenshots/02-main-light.png) |

| Inline caption editing | Settings | First launch |
| --- | --- | --- |
| ![Editing a caption in the grid](docs/screenshots/04-edit-caption.png) | ![Settings dialog, light theme](docs/screenshots/05-settings-light.png) | ![Choose your look dialog](docs/screenshots/03-choose-your-look.png) |

The old-look pictures are from an earlier version: today there are also an **Edit** menu, a **Trigger word** field and
three more Settings tabs (Video clips, Caption check, vast.ai machines).

## What it does

- Add images or folders (or drag and drop them). A thumbnail grid shows an editable caption box under every image.
- Captions live in `image.txt` next to `image.png`. Editing a box writes the file, and creates it if needed.
- Save, edit and delete your own system prompts. A prompt can remember its settings (prefix, max new tokens, temperature
  and more): tick **Also remember these settings** in **Save as**, and picking the prompt sets them.
- **Multi-GPU**: **Parallel** (one model copy per GPU, images shared out) or **Split** (one model over several GPUs).
- Works with any OpenAI-compatible server too (LM Studio, Ollama, vLLM…). List several addresses to caption in parallel.
- A run shows its speed and the time left.
- Dark (default) or light theme: the first launch asks, and **View ▸ Light mode** switches any time.

| Feature | Where | In short |
| --- | --- | --- |
| [Caption check](#caption-check) | **Needs review** filter | Marks captions that look wrong |
| [Review progress, sort](#review-progress-and-sorting) | **Edit** menu, toolbar | Mark captions as checked, also over days; sort and filter |
| Check against image | **Captions** menu | The model lists caption details that don't match the image. It changes nothing |
| [Re-caption flagged](#caption-check) | **Captions** menu | Captions only the marked images again |
| [Placeholders](#placeholders-and-folder-settings) | Prompts, prefix, suffix | `{folder}`, `{filename}`, `{trigger}` per image |
| Two prompts in one run | **Second prompt** box | The second prompt refines the first answer (`{previous}`), or both are joined |
| [Folder settings](#placeholders-and-folder-settings) | **Captions** menu | A folder gets its own prompt, prefix, suffix, trigger word |
| [Video clips](#video-clips) | Listed like images | Captioned from still frames. **Needs ffmpeg and ffprobe on PATH** |
| [Compare prompts](#compare-prompts) | **Captions** menu | 2 or 3 prompts side by side on 1 to 4 images |
| [Export dataset](#export-dataset) | **File** menu | Copies images and captions into a new dataset folder |
| [Bulk edits, undo](#edit-many-captions-at-once) | **Edit** menu | Find and replace, add text, remove banned words |
| [Restore points, run review](#restore-points-and-run-review) | **Captions** menu | Brings old captions back; steps through what a run changed |
| [Tags and words](#edit-many-captions-at-once) | **View** menu | Counts, filters, renames and deletes tags |
| [Large preview](#large-preview) | `Space` | The image at full size next to its caption |

### Caption check

Captions that look wrong get an amber **!** on their card and a short reason next to the file name (hover for the
whole reason). The **Needs review** filter shows only those.

<details>
<summary>What it finds, and how to caption those images again</summary>

It finds:

- captions cut off by the token limit or mid-sentence
- refusals, and chat text ("Sure, here is…")
- "This image shows…"
- markdown or leftover model tokens
- repeated phrases, and duplicates
- captions much shorter or longer than the rest
- captions too long for the model you train, once you set **Training for** in **Settings ▸ Caption check** (an estimate)
- words you flag yourself

Two more checks look for words you name in **Settings ▸ Caption check**:

- **Required words**: a caption is flagged as "missing word" when it lacks one, for example your trigger word (the
  prefix counts).
- **Banned words**: flagged as "banned word".

Switch each check on or off in **Settings ▸ Caption check**.

**Captions ▸ Re-caption flagged…** captions again only the flagged images among those the grid shows (not the ones you
marked as checked). A small dialog asks for the prompt (the current one, or a saved one) and **Max new tokens** for this
run only; neither is saved. It runs like **Caption selected**, replaces those captions and is one undo step.

</details>

### Review progress and sorting

**Edit ▸ Mark as checked** (Ctrl+M) ticks off captions you have looked at. The marks survive a restart, so a big dataset
can be reviewed over several days.

<details>
<summary>How marks, filters and sorting work</summary>

- **Ctrl+Shift+Enter** in the large preview saves, marks as checked and goes to the next image.
- The **Not checked** filter shows what is left, and the totals say "120 of 500 checked".
- A mark goes when the caption changes. It hides only the problems that showed when you set it.
- Marks are kept in the app's settings folder by file path. Moving or renaming a dataset folder loses them.
- **Sort** by folder and name, caption length or problem. Cards don't jump while captions change; **Sort again** updates
  the order. **Caption all** and the large preview follow it.
- Under **Needs review**, pick one problem, such as "cut off".

</details>

### Placeholders and folder settings

`{folder}`, `{filename}` and `{trigger}` in a prompt become each image's own text. **Captions ▸ Folder settings…** gives
a folder its own prompt and trigger word, for a list that mixes folders (two people, or a person and a style).

<details>
<summary>How placeholders work</summary>

| Placeholder | Becomes |
| --- | --- |
| `{folder}` | The image's folder name |
| `{filename}` | Its file name without the extension |
| `{trigger}` | The **Trigger word** field in the prompt dock's OUTPUT section |

- They work in the system prompt, the user message, the **Caption prefix**, the **Caption suffix** and the required
  words.
- Underscores in a folder or file name become spaces (`red_dress` gives "red dress").
- Any other `{text}`, such as a JSON example, stays as written.
- **Preview** shows the filled text for the first selected image (or the first one in the grid).

</details>

<details>
<summary>How folder settings work</summary>

- Pick a folder and tick **Override** for each field it should change: **system prompt**, **user message**, **caption
  prefix**, **caption suffix**, **trigger word**. A field left unticked uses the main setting. **Remove settings** takes
  them all off again.
- The nearest folder with settings wins: they also cover its subfolders, unless a subfolder has its own.
- They are kept in the app's own settings; nothing is written into your dataset folders.
- They apply when captioning on this PC, in **Caption on vast.ai** (the run keeps a copy, so a result read after a
  restart uses the same values), in **Preview** (which says when a folder's settings apply) and in the caption check
  (the prefix, suffix and trigger word, and so the `{trigger}` in required words, are the image's folder's).

</details>

### Video clips

Clips (`.mp4 .mov .webm .mkv .avi .m4v`) are listed, previewed and captioned like images; the caption of `clip.mp4` is
`clip.txt` next to it. This needs **ffmpeg and ffprobe on PATH** (`winget install Gyan.FFmpeg`, then restart the app).

<details>
<summary>What the model sees, and the clip settings</summary>

- The model reads pictures, so the app takes **Frames per clip** (default 4, 1 to 8) evenly spaced still frames out of
  each clip with ffmpeg and sends them together in **one** request, in time order.
- The model must read several images at once. If the server refuses them the message says so; try Frames per clip = 1.
- The frames are sent at the smaller of **Frame size** (default 768 px, **Settings ▸ Video clips**) and **Resize longest
  image side to**, so several frames do not overflow the context.
- **Settings ▸ Video clips** also holds the clips' own **system prompt** and **user message**. A clip uses those instead
  of the main prompt and any folder's own prompts. The folder's prefix, suffix and trigger word still apply, and the
  placeholders work.
- The grid shows the clip's middle frame with a **clip** mark. The large preview (Space) shows the frames the model
  will get, no playback.
- **Export dataset** copies clips and their captions too (big files in pieces, so Cancel works at once).
- Without ffmpeg clips are still listed, with a plain placeholder, and captioning one fails with that hint while the
  images carry on.
- **Compare prompts** and **Caption on vast.ai** work on images only: they leave clips out and say how many.

</details>

### Compare prompts

**Captions ▸ Compare prompts…** (also in the right-click menu) runs 2 or 3 prompts, or one prompt 2 or 3 times, on 1 to
4 selected images and shows the captions side by side.

<details>
<summary>More about comparing</summary>

- Choose which caption to keep for each image, or keep the current one.
- Nothing is written until you save, and the kept captions are one undo step. A caption that could not be saved is in
  the log.
- It works with the local servers or external endpoints, not on vast.ai, and not while a captioning job is running.

</details>

### Export dataset

**File ▸ Export dataset…** (also **Export selected…** in the right-click menu) copies the images and their captions into
a **new dataset folder**. Your own images and caption files are never changed.

<details>
<summary>Folder, repeats and what is copied</summary>

- The new folder goes in RulZ Trainer's `datasets` folder by default, so it shows up in the Trainer's list. The app
  looks for a `RulzTrainer` folder next to it, or asks you to find it. Any other place needs its full path.
- The dataset name takes up to 64 letters, digits, spaces and `- _ .`.
- Choose all listed images or only the selected ones. Images without a caption are always left out and counted; **Leave
  out flagged images** also skips the ones the caption check flags.
- Each source folder keeps its name. A **repeat count** above 1 (up to 100) exports it as `N_name` (for example
  `10_anna`). RulZ Trainer reads those names only when its **Folder repeats** setting is on, Kohya and OneTrainer always.
- A folder whose own name starts with a number (`5_anna`) counts as that many repeats; the dialog says so. A year or a
  date is part of the name (`2024_trip`). When another folder has a repeat count it is exported as `1_2024_trip`, so a
  trainer does not repeat it 2024 times.
- **Leave out images not checked** keeps only the captions you marked as checked.
- **Leave the trigger word out** takes "ohwx," off the start of the exported copies, because RulZ Trainer adds the trigger
  word itself. Off at first; your own captions stay as they are.
- **Also write metadata.jsonl** adds a Hugging Face image-folder file for other trainers.
- The captions are the ones in the list now. Everything is copied into `<name>.rulz-partial`, which is renamed only when
  all of it is copied, and removed when you cancel or a file can't be read.
- The copy runs in the background with a progress bar and checks the free space first.

</details>

### Edit many captions at once

The **Edit** menu changes the selected images' captions, or those of all images the grid shows. **View ▸ Tags and words**
counts what is in them. **Undo and redo** (Ctrl+Z / Ctrl+Y) cover all of it.

<details>
<summary>Find and replace, banned words, tags, undo</summary>

- **Find and replace** (Ctrl+H) and **Add text to captions**: plain text or a regular expression, match case, whole
  words, and a live count of what would change before you apply it. An image without a caption never gets one this way.
- **Remove banned words…** takes the **Banned words** out: whole words or phrases in any case, then the commas and
  spaces around them are tidied up ("a woman, blonde hair, smiling" becomes "a woman, smiling"). It lists before and
  after first, skips a caption that would end up empty, and is one undo step.
- **View ▸ Tags and words** opens a panel that counts the tags (comma-separated) or the words in all captions. Click a
  row to show only the images with it, **Clear** shows all again. **Rename…** and **Delete…** change that tag or word in
  every caption that has it: each lists before and after first, and is one undo step.
- **Undo and redo** cover typing, bulk edits, clearing captions and captions written by a captioning run, one step per
  edit or per run (the last 30 steps).

</details>

### Restore points and run review

Before a run or a bulk change writes a caption, its old text is saved to disk. **Captions ▸ Restore points…** brings it
back, also after the app was closed or crashed. After a run, **Review changes** steps through what it changed.

<details>
<summary>What is covered, and the review keys</summary>

- A restore point is made by every captioning run (here or on vast.ai), bulk edit, tag rename or delete, **Clear
  captions**, **Remove banned words** and **Compare prompts** save. Typing in a single caption box makes none.
- Pick a point, compare before and now, tick what to bring back. Restoring can be undone and makes its own point.
- Points are kept for 30 days, and always the last 10. **Delete all…** removes them; your captions stay as they are.
- A caption changed since is marked, not ticked, and never overwritten by a revert.
- **Captions ▸ Review last run…** (or the button that appears when a run ends) shows only the captions the run changed,
  with the changed words marked. It also works after a restart, and for captions recovered from vast.ai whose images
  are not in the list.

| Key | Does |
| --- | --- |
| **K** | Keep, go to the next |
| **R** | Revert; again undoes that |
| **E** | Edit the caption |
| **Ctrl+Enter** | In the box: saves and goes to the next one |

</details>

### Large preview

Press **Space** on the grid, double-click a thumbnail, or use **View ▸ Preview** (or **Preview** in the right-click
menu) to see the image at full size next to its caption.

<details>
<summary>Keys</summary>

| Key | Does |
| --- | --- |
| **Page Down / Page Up** | Next / previous image (so do **Right / Left** when the caption box is not selected) |
| **Ctrl+Enter** | Saves and goes to the next one |
| **Tab** | Switches between the image and the caption box |
| **Mouse wheel, drag** | Zooms, moves the image |
| **Double-click, Ctrl+0** | Whole image or 100%; whole image |
| **Esc** | Closes |

Only text you typed is saved. The preview steps through the images in the order and filter the grid shows, and the
caption check's findings for the image are listed under the caption.

</details>

## The new look (preview)

2.4.0 brings a preview of the new RulZ look. Click **Try the new UI** at the right end of the toolbar to switch,
and **Settings > Back to the old UI** to go back. The switch is live: your list, the selection, the filter, the
prompt, a caption you are typing, a running job and the servers all stay. Nothing else changes: the same captions,
prompts and settings.

![The caption grid in the new look](docs/screenshots/06-new-look.png)

<details>
<summary>What is where in the new look</summary>

- **One screen with a rail** on the left: the running ring at the top, then **Tags and words**, **Log**, **Help**,
  light or dark, and **Settings** at its foot. Light or dark switches at once; the others open a side panel over the
  right of the window, which Esc closes.
- **No menu bar.** Its commands are in the header (**Add**, **Export**, **vast.ai**), the **Edit** menu at the end
  of the command bar (Find and replace, Add text, Remove banned words, Folder settings, Compare prompts, Clear list)
  and the selection bar. Every shortcut works as before.
- **Caption all** is the one red button. Its arrow has **Caption selected** and **Re-caption flagged**. While a job
  runs it becomes **Stop** (Esc).
- **The filter is chips with counts**: All, Missing, Captioned, Review, Failed. The totals sit under the title.
- **A selection bar** shows while images are selected: Caption selected, Compare prompts, Export selected, Mark as
  checked, Clear captions, Remove. The right-click menu is still there.
- **The prompt panel** is fixed on the left and folds to a strip. **Save as** and **Delete** are in its **⋯** menu,
  and **Skip captioned images** and **Revise captions** are switches.
- **Activity** (click the ring): the job's progress, the latest message, failures and warnings, Stop; the local
  servers with Start and Stop; and open vast.ai runs. The ring shows a dot while servers are loaded, and the Log
  button a dot when a job has written to the log.
- **Settings** is a side panel: the six tabs as sections with **Apply**, then **Look** (Light mode, **Page size**
  75 to 110 %, 90 % at first, and Back to the old UI), applied at once. Ctrl+, opens it.
- **Preview** gets a header with the file name, "7 of 12", a **Needs review** badge and **Previous**, **Next** and
  **Save and next** buttons. The keys are the same.
- **F6** moves between the prompt panel, the command bar and the grid (**Shift+F6** goes back).

</details>

The new look's icons are from [Lucide](https://lucide.dev) (ISC license, see `THIRD_PARTY_NOTICES.md`).

## Run

Double-click `run.bat` (creates a venv and installs PySide6 + requests on first run). It needs Python 3.10+ on
PATH. If that first run was interrupted, run it again: it installs whatever is missing.

## Set up the model (managed mode)

1. **llama.cpp**: download `llama-bXXXX-bin-win-cuda-13.x-x64.zip` + `cudart-llama-bin-win-cuda-13.x-x64.zip` from
   <https://github.com/ggml-org/llama.cpp/releases> (CUDA 13 builds support RTX 50-series) and unzip both into a
   `llama.cpp\` folder next to `main.py`, where it's auto-detected (a `llama.cpp\` folder beside the
   app's folder is used first, if there is one). Unzip newer builds over it to update.
   Installing the app with the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher
   does this for you.
2. Download a vision-capable **GGUF** model and its **mmproj** file (e.g. Qwen2.5-VL / Qwen3-VL, Gemma 3, InternVL, MiniCPM-V, Mistral Small 3.x vision).
3. Settings ▸ Backend: choose the exe, model and mmproj. Settings ▸ GPUs: tick GPUs and the mode.
   For a server you run yourself, enter its address instead. Without `http://` or `https://` in front, an address on this
   PC or your network gets http and a hosted one https.
4. Press **Caption all** (or select images ▸ **Caption selected**). The servers start on first use and stay loaded; **Server ▸ Stop servers** frees VRAM.

### Which GPU mode?
- *Parallel*: fastest when the model + context fits on each card. Mixed cards are fine; each gets its own server.
- *Split*: needed when the model doesn't fit on one card. Use *Tensor split* for uneven ratios (e.g. `16,16`).

<details>
<summary>More about servers and GPUs</summary>

- *Concurrent requests per server* adds batching on a server at the cost of VRAM (context is multiplied).
- GPU numbers match `nvidia-smi`, so ticking GPU 1 uses the card `nvidia-smi` calls GPU 1, even on mixed cards.
- With no GPU ticked, one llama-server starts and picks the GPUs itself (one copy of the model spread over all
  of them).
- If one server stops responding during a run, the other servers take over its images. If none respond,
  captioning stops and the remaining images stay uncaptioned (not failed).
- The servers close with the app, even if it crashes, so they never keep holding VRAM.
- llama-server's prompt cache (a copy in RAM of every finished prompt, up to 8 GB per server) is off, because each
  image makes a new prompt and the copies are never used again. To turn it on, add e.g. `--cache-ram 8192` to
  *Extra llama-server args*.

</details>

## Caption on vast.ai

**Server ▸ Caption on vast.ai…** rents a GPU on [vast.ai](https://vast.ai), has it download an uncensored vision
model from Hugging Face, uploads your images, captions them there and brings the captions back. They are written next
to the images exactly as in a local run: the same prefix, suffix, placeholders, caption check and "kept your edit"
rules, and the whole run is one undo step. At the end the instance is destroyed or stopped, as you chose before renting.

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
| Images | | All shown, or the selected ones. *Skip images that already have a caption* applies as for **Caption all**. Video clips are left out and counted |
| Model | | One per VRAM size (below), or a custom one |
| Parallel requests | 4 | 2 for the models above 48 GB and for a custom model |
| Context per request | 4096 | |
| Hour cap | 6 | 1 to 72 hours |
| When finished | Destroy | Or stop |

**Search offers** lists only offers that can hold the whole model on GPU, cheapest first (at the same price one GPU
before several), with an estimated cost. **Rent and caption** shows the GPU, $/h, the hour cap and the estimate once
more before anything is rented.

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

### Favorite and ignored machines

The star on an offer lists its machine first from then on; **Ignore** hides it from every later search.

<details>
<summary>More about the lists</summary>

- Each can have a note, such as "slow download". "N ignored · Show" brings hidden ones back with **Un-ignore**.
- While a run is open, **Favorite** and **Ignore this machine** (also in the Server menu) mark the machine you rented;
  they never stop the run.
- Settings, **vast.ai machines**, lists both.
- The lists mark the machine, not the offer, and are shared with every RulZ app that rents on vast.ai
  (`%APPDATA%\RulZ AI Tools Suite\vast-machines.json`).

</details>

### How the VRAM fit works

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

### Destroy or stop when finished

- **Destroy when finished** (the default): the instance and its disk are deleted and billing ends. The app destroys
  it only after every uploaded image has its result on this PC; if any is missing, it stops the instance instead
  and says so, so nothing is lost. (A run that failed before it captioned anything is destroyed: there is
  nothing on it to keep.)
- **Stop when finished**: the GPU billing ends, but a stopped instance keeps billing for its disk, and may not start
  again if its GPU gets rented by someone else. Destroy it on vast.ai when you no longer need it.
- **Stop** during the run asks whether to destroy or stop the instance now.

### Safety stop and hour cap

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

### Recovery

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

### Costs

What you pay vast.ai:

- the offer's $/h (the GPU plus the disk the app asks for: model + mmproj + twice the upload + 20 GB) for as long as the
  instance runs
- traffic, billed per GB (offers over $0.02/GB are not listed), mostly the model download
- the disk of a stopped instance until it is destroyed

The estimate in the list is rough: download and load time from the offer's speed, plus a seconds-per-image figure per
model.

## Tips

- Keep **Disable thinking** on (Settings ▸ Generation) for reasoning models like Qwen3.5/3.6 and Gemma 4, otherwise
  they spend the whole token budget thinking and return nothing.
- Images that share a name (`photo.png` and `photo.jpg`) share one caption file, `photo.txt`. The app warns
  when you add them: rename or remove one of each pair.
- "Skip images that already have a caption" applies to *Caption all*; *Caption selected* always overwrites.

<details>
<summary>Captioning and the caption check</summary>

- Prefix/suffix fields add a trigger word or fixed text to every generated caption. An empty reply or
  unfinished thinking counts as a failure, so a caption is never just the prefix.
- A caption cut off by *Max new tokens* is still saved, with a warning in the log, and shows up under
  **Needs review**.
- The caption check uses no model: it reads the text only, so it is quick even on 20,000 captions, and it can
  be wrong. When a flagged caption is fine, select it and use **Edit ▸ Mark Selected as Checked**; the mark
  stays away until the caption changes or the app closes.
- Images you remove (or clear) during a run are skipped instead of captioned for nothing.
- When a captioning job that ran a minute or more ends (not one you stopped), the RulZ AI Tools Suite launcher shows a notification.
- The log (View ▸ Log) shows llama-server output, useful if a model fails to load.

</details>

<details>
<summary>Revise existing captions</summary>

**Revise existing captions** (2.6.0, under the skip option; a switch in the new look): the model is shown each image's
caption along with the image and corrects it. Use it when the old captions name things the model can't tell apart by
itself.

- What is wrong for the image is changed; what is right stays in the same words, names and style words included.
- The caption prefix and suffix are taken off before it is handed over and put back on the reply. A trigger word in the
  prefix or suffix goes with them; any other stays in the caption, and the model is told to keep it.
- An image with no caption yet is captioned from scratch, and *Caption all* then takes every image (Skip is off), except
  a caption file that couldn't be read.
- It works the same on vast.ai. Undo brings the old captions back.

</details>

<details>
<summary>Files, saving and undo</summary>

- Undo only covers caption changes made in the app. If another program changed a caption file since, undo
  leaves that file alone and the status bar says so. Undo and redo are off while captioning runs.
- Big folders are added in the background, so the window stays usable while they load. Images in subfolders
  stay grouped by folder.
- A caption is saved as a new file that then replaces the old one, so a full disk, a dropped network drive or
  a crash while saving leaves the old caption as it was. (When another program keeps the file open, it is
  written in place instead, as before.)
- If a caption file changes on disk while its image is being captioned (another program wrote it), the file is
  kept and the log says so. A caption file that can't be read is shown in red, skipped by *Caption all* when
  "skip existing" is on, and never replaced by a caption you haven't seen.
- A caption you typed that could not be saved is kept in its box. Quitting, clearing the list or removing the image
  tries to save it again first, and asks before it is dropped. Bulk edits, undo and redo leave such a caption alone and
  say so.
- The app can be open twice. Each window saves only the settings and prompts that were changed in it, and shows the
  other window's changes after a restart.

</details>

<details>
<summary>A broken settings or prompts file</summary>

If `settings.json` or `prompts.json` is broken (not valid JSON, a value of the wrong type or a number far too large, an
entry that isn't a prompt), it is moved or copied aside as `settings.bad-<time>.json` / `prompts.bad-<time>.json` (so a
hand edit gone wrong can be repaired) and the defaults, or the parts that were fine, are used. A file that
can't be opened at all (another program has it locked) is left alone: the app doesn't save over it while it
runs, and says so when you press OK in Settings or save a prompt.

</details>

## Send to other RulZ apps

With the RulZ AI Tools Suite launcher installed, folders can come here from the Image Preparer, and a dataset folder can
go on to RulZ AI Trainer. The launcher always asks you first, and nothing is moved or copied by either app.

<details>
<summary>Receiving and sending</summary>

- **Receiving:** a folder sent by the Image Preparer is added to the list with its subfolders, like **Add folder (with
  subfolders)**. The window comes forward and the status bar says what arrived and from whom, also when the folder held
  no images or all of them were in the list already. What is in the list, and any caption you are typing, stays. While
  a dialog or a menu is open the folder waits and is added when it is closed; captioning running does not hold it up,
  just as **Add folder** works then too. A hand-over that cannot be used gives a message instead.
- **Sending:** after **Export dataset** the dialog has a **Send to RulZ AI Trainer** button beside **Show in Explorer**
  that sends the exported folder; it says so when captioning was still running or images failed, because the dataset
  may then be incomplete. **File > Send folder to RulZ AI Trainer...** sends the folder all listed images lie in (or
  under), saving open captions first. It is off, with the reason in its tooltip, while captioning runs, when the list
  is empty, or when the images are not in one folder (use **Export dataset** then). RulZ AI Trainer reads the whole
  folder, so you are asked first when it holds images that are not in the list or listed images have no caption.
- Sending needs the launcher's shortcut in `%APPDATA%\RulZ AI Tools Suite\send`, which the launcher makes itself;
  without it the button and menu entry are not shown. `RULZ_SEND_DIR` names another folder, or blank turns Send to off.
- `rulz-receive.json` next to `main.py` tells the launcher this app can receive folders.

</details>

## Settings folder

Settings, the theme choice, saved prompts, checked marks, restore points and the records of vast.ai runs are stored in `%APPDATA%\RulzCaptioner`.
So are the captions from a vast.ai machine that a launcher workflow rented (`workflow_rentals`), until the workflow has them. Leave
that folder alone while a workflow is unfinished: without it the app cannot tell that a machine may be deleted.
**`settings.json` also holds any API keys and tokens you saved: do not share it.** Set the environment variable
`RULZ_CAPTIONER_DIR` to use another folder instead (for a portable setup or for testing with a fresh
profile).

## License

Open source under the [MIT License](LICENSE). llama.cpp, which you download separately, has its own MIT license.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
