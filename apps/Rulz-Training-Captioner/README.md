# Rulz Training Captioner

Windows desktop app for captioning image datasets with a local vision LLM.

| Dark | Light |
| --- | --- |
| ![Caption grid, dark theme](docs/screenshots/01-main-dark.png) | ![Caption grid, light theme](docs/screenshots/02-main-light.png) |

| Inline caption editing | Settings | First launch |
| --- | --- | --- |
| ![Editing a caption in the grid](docs/screenshots/04-edit-caption.png) | ![Settings dialog, light theme](docs/screenshots/05-settings-light.png) | ![Choose your look dialog](docs/screenshots/03-choose-your-look.png) |

- Add images, folders (or drag & drop). Thumbnail grid with an editable caption box under every image.
- Captions live in `image.txt` next to `image.png`. Editing a box (adding or removing text) writes the file, creating it if needed.
- Save/edit/delete your own system prompts (stored in `%APPDATA%\RulzCaptioner\prompts.json`).
- Multi-GPU: **Parallel** (one model copy per GPU, images shared out) or **Split** (one model spread across GPUs with `--split-mode layer`, plus `--tensor-split` when you give ratios).
- Works with any OpenAI-compatible server too (LM Studio, Ollama, vLLM…); list several URLs to caption in parallel.
- Dark (default) or light theme: the first launch asks which look you want; switch any time with **View ▸ Light mode**.
- **Caption check**: captions that look wrong get an amber **!** on their card and a short reason next to the
  file name (hover for the whole reason). Show only those with the **Needs review** filter. It finds captions
  cut off by the token limit or mid-sentence, refusals, chat text ("Sure, here is…"), "This image shows…",
  markdown or leftover model tokens, repeated phrases, captions much shorter or longer than the rest,
  duplicates, and words you flag yourself. Two more checks look for words you name in **Settings ▸ Caption
  check**: **Required words** (a caption is flagged as "missing word" when it lacks one, for example your
  trigger word; the prefix counts) and **Banned words** (flagged as "banned word"). Switch each check on or off
  in **Settings ▸ Caption check**.
- **Placeholders** in prompts: `{folder}` (the image's folder name), `{filename}` (its file name without the
  extension) and `{trigger}` (the **Trigger word** field in the prompt dock's OUTPUT section) work in the system
  prompt, the user message, the **Caption prefix**, the **Caption suffix** and the required words, and each image
  gets its own text. Underscores in a folder or file name become spaces (`red_dress` gives "red dress"). Any
  other `{text}`, such as a JSON example, stays as written. **Preview** shows the filled text for the first
  selected image (or the first one in the grid).
- **Captions ▸ Re-caption flagged…** captions again only the images the caption check flags (the ones **Needs
  review** shows, not counting those you marked as checked) among the images the grid shows. A small dialog asks
  for the prompt (the current one, or a saved one) and **Max new tokens** for this run only; neither is saved.
  It runs like **Caption Selected**, replaces those captions and is one undo step.
- **Captions ▸ Folder settings…** gives a folder of the list its own **system prompt**, **user message**, **caption
  prefix**, **caption suffix** and **trigger word**, for a list that mixes folders (two people, or a person and a
  style). Pick a folder, tick **Override** for each field it should change; a field left unticked uses the main
  setting. The nearest folder with settings wins: a folder's settings also cover its subfolders, unless a
  subfolder has its own. The settings are kept in the app's own settings, nothing is written into your dataset
  folders. They apply when captioning on this PC, in **Caption on vast.ai** (the run keeps a copy, so a result
  read after a restart uses the same values), in **Preview** (which says when a folder's settings apply) and in
  the caption check (the prefix, suffix and trigger word, and so the `{trigger}` in required words, are the
  image's folder's).
- **Video clips (2.0.0)**: clips (`.mp4 .mov .webm .mkv .avi .m4v`, the six RulZ Trainer reads) are listed, previewed
  and captioned like images; the caption of `clip.mp4` is `clip.txt` next to it. The model reads pictures, so the
  app pulls **Frames per clip** (default 4, 1 to 8) evenly spaced still frames out of each clip with ffmpeg and sends
  them together in **one** request, in time order: the model must read several images at once (if the server refuses
  them the message says so; try Frames per clip = 1). The frames are sent at the smaller of **Frame size** (default
  768 px, **Settings ▸ Video clips**) and **Resize longest image side to**, so several frames do not overflow the
  context. **Settings ▸ Video clips** also holds the clips' own **system prompt** and **user message**; a clip uses
  those instead of the main prompt and any folder's own prompts (the folder's prefix, suffix and trigger word still
  apply, and the `{folder}` `{filename}` `{trigger}` placeholders work). The grid shows the clip's middle frame with a
  **clip** mark; the large preview (Space) shows the frames the model will get, no playback. **Export dataset**
  copies clips and their captions too (big files in pieces, so Cancel works at once). It needs **ffmpeg and
  ffprobe on PATH** (`winget install Gyan.FFmpeg`, then restart the app); without them clips are still listed, with a
  plain placeholder, and captioning one fails with that hint while the images carry on. **Compare prompts** and
  **Caption on vast.ai** work on images only: they leave clips out and say how many.
- **Captions ▸ Compare prompts…** (also in the right-click menu) runs 2 or 3 prompts, or one prompt 2 or 3 times,
  on 1 to 4 selected images and shows the captions side by side. Choose which one to keep for each image (or keep
  the current caption); nothing is written until you save, and the kept captions are one undo step. It works with
  the local servers or external endpoints, not on vast.ai, and not while a captioning job is running.
- **File ▸ Export dataset…** (also **Export selected…** in the right-click menu) copies the images and their
  captions into a **new dataset folder**, by default in RulZ Trainer's `datasets` folder so it shows up in the
  Trainer's list (the app looks for a `RulzTrainer` folder next to it, or asks you to find it). Choose all listed
  images or only the selected ones. Images without a caption are always left out and counted; **Leave out flagged
  images** also skips the ones the caption check flags. Each source folder keeps its name in the new dataset, and
  a **repeat count** above 1 exports it as `N_name` (for example `10_anna`): RulZ Trainer reads those names only
  when its **Folder repeats** setting is on, Kohya and OneTrainer always. **Also write metadata.jsonl** adds a
  Hugging Face image-folder file for other trainers. The captions are the ones in the list now, and your own
  images and caption files are never changed: everything is copied into `<name>.rulz-partial`, which is renamed
  only when all of it is copied, and removed when you cancel or a file can't be read. The copy runs in the
  background with a progress bar and checks the free space first.
- **Edit ▸ Remove banned words…** takes the **Banned words** out of the captions of the selected images or all
  images shown: whole words or phrases in any case, then the commas and spaces around them are tidied up
  ("a woman, blonde hair, smiling" becomes "a woman, smiling"). It lists before and after for the changed
  captions first, skips a caption that would end up empty, and is one undo step.
- **Edit ▸ Find and Replace** (Ctrl+H) and **Edit ▸ Add Text to Captions** change many captions at once, on the
  selected images or on all images the grid shows: plain text or a regular expression, match case, whole
  words, and a live count of what would change before you apply it.
- **Review changes** after a captioning run (**Captions ▸ Review last run…**, or the button that appears when the run
  ends) steps through only the captions it changed: the image, the old and the new text with the changed words marked.
  `K` keeps, `R` reverts, `E` edits. It also works after a restart, and for captions recovered from vast.ai whose
  images are not in the list. A caption changed since the run is marked and never overwritten by a revert.
- **Captions ▸ Restore points…** brings back the captions from before a run or a bulk change, also after the app was
  closed or crashed: pick one, compare before and now, tick what to bring back. One is made by every captioning run,
  bulk edit, tag rename or delete, **Clear captions**, **Remove banned words** and **Compare prompts** save. The old
  text is on disk before a caption file is written. Points are kept for 30 days, and always the last 10. Restoring can
  be undone and makes its own restore point. Typing in a single caption box makes none.
- **Undo and redo** (Ctrl+Z / Ctrl+Y) for caption changes: typing, bulk edits, clearing captions and captions
  written by a captioning run, one step per edit or per run (the last 30 steps).
- **Large preview**: press **Space** on the grid, double-click a thumbnail, or use **View ▸ Preview** (or
  **Preview** in the right-click menu) to see the image at full size next to its caption. Edit the caption there;
  only text you typed is saved. **Page Down / Page Up** go to the next / previous image (so do **Left / Right**
  when the caption box is not selected), **Ctrl+Enter** saves and goes to the next one, **Tab** switches between
  the image and the caption box, **Esc** closes. It steps through the images in the order and filter the grid
  shows, and the caption check's findings for the image are listed under the caption.
- **View ▸ Tags and words** opens a panel that counts the tags (comma-separated) or the words in all captions.
  Click a row to show only the images with it in the grid, **Clear** shows all again. **Rename…** and
  **Delete…** change that tag or word in every caption that has it: each lists before and after first, and is
  one undo step.

## The new look (preview)

2.4.0 brings a preview of the new RulZ look. Click **Try the new UI** at the right end of the toolbar to switch,
and **Settings > Back to the old UI** to go back. The switch is live: your list, the selection, the filter, the
prompt, a caption you are typing, a running job and the servers all stay. Nothing else changes: the same captions,
prompts and settings.

![The caption grid in the new look](docs/screenshots/06-new-look.png)

- **One screen with a rail** on the left: the running ring at the top, then **Tags and words**, **Log**, **Help**,
  light or dark, and **Settings** at its foot. Each opens a side panel over the right of the window; Esc closes it.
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
- **F6** moves between the prompt panel, the command bar and the grid.

The new look's icons are from [Lucide](https://lucide.dev) (ISC license, see `THIRD_PARTY_NOTICES.md`).

## Run

Double-click `run.bat` (creates a venv and installs PySide6 + requests on first run). It needs Python 3.10+ on
PATH. If that first run was interrupted, delete `.venv` and run it again: the packages are only installed when
`.venv` doesn't exist yet.

## Set up the model (managed mode)

1. **llama.cpp**: download `llama-bXXXX-bin-win-cuda-13.x-x64.zip` + `cudart-llama-bin-win-cuda-13.x-x64.zip` from
   <https://github.com/ggml-org/llama.cpp/releases> (CUDA 13 builds support RTX 50-series) and unzip both into a
   `llama.cpp\` folder next to `main.py`, where it's auto-detected. Unzip newer builds over it to update.
   Installing the app with the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher
   does this for you.
2. Download a vision-capable **GGUF** model and its **mmproj** file (e.g. Qwen2.5-VL / Qwen3-VL, Gemma 3, InternVL, MiniCPM-V, Mistral Small 3.x vision).
3. Settings ▸ Backend: choose the exe, model and mmproj. Settings ▸ GPUs: tick GPUs and the mode.
4. Press **Caption All** (or select images ▸ **Caption Selected**). The servers start on first use and stay loaded; **Server ▸ Stop Servers** frees VRAM.

### Which GPU mode?
- *Parallel*: fastest when the model + context fits on each card. Mixed cards are fine; each gets its own server.
- *Split*: needed when the model doesn't fit on one card. Use *Tensor split* for uneven ratios (e.g. `16,16`).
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

## Caption on vast.ai

**Server ▸ Caption on vast.ai…** rents a GPU on [vast.ai](https://vast.ai), has it download an uncensored vision
model from Hugging Face, uploads your images, captions them there and brings the captions back: they are written
next to the images exactly as in a local run (the same prefix, suffix, caption check, "kept your edit" rules, and
the whole run is one undo step). At the end the instance is destroyed or stopped, as you chose before renting.

Placeholders (`{folder}`, `{filename}`, `{trigger}`) work here too: each image is sent its own filled prompt, and the
prefix and suffix are filled for each image when its caption is written (also when the captions are downloaded
after a restart).

**Tested live with the 16 GB model only.** A full run (one RTX A4000, 10 images) rented, installed llama.cpp `b12407`
(the Linux CUDA 12.8 release packages, no checksum pinned), downloaded the model, captioned every image, wrote the
captions and destroyed the instance in about 8 minutes. The instance's own stop request (the safety stop) was also
checked on a real instance. The 24-96 GB models, multi-GPU instances, **Stop when finished** and recovery after a
restart have not been run live yet: try a few images first.

What you need:
- A vast.ai API key: pasted in the dialog (**Save key** keeps it in Settings, shown masked), or `VAST_API_KEY`,
  or the key `vastai set api-key` saved.
- Your SSH key added to your vast.ai account; the app uses the system `ssh` and `scp` (Windows' OpenSSH).
- A Hugging Face token only for a custom model that needs one. It goes into the instance's environment only.

The dialog: which images (all shown, or the selected ones; *Skip images that already have a caption* applies as
for **Caption All**), the model, parallel requests (4 for the 16–48 GB models, 2 for the larger ones), context per
request (4096), the hour cap, and what happens at the end. **Search offers** lists only offers that can hold the
whole model on GPU, cheapest first (at the same price one GPU before several), with an estimated cost.
**Rent and caption** shows the GPU, $/h, the hour cap and the estimate once more before anything is rented.

**Favorite and ignored machines** (1.9.0): the star on an offer marks its machine as a favorite (listed first from
then on), and **Ignore** hides the machine from every later search, each with an optional note such as "slow
download". "N ignored · Show" brings hidden ones back with **Un-ignore**. While a run is open, **Favorite** and
**Ignore this machine** (also in the Server menu) mark the machine you rented; they never stop the run. Settings,
**vast.ai machines**, lists both. The lists mark the machine, not the offer, and are shared with every RulZ app that
rents on vast.ai (`%APPDATA%\RulZ AI Tools Suite\vast-machines.json`).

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

### How the VRAM fit works

Offers with 1 to 4 GPUs of one kind are considered. llama.cpp spreads a model over several GPUs by whole layers
(`--split-mode layer`), and the vision projector, the context (KV cache) and the working buffers sit on the first
GPU, so the app checks each GPU, not the total: every GPU needs its share of the model (plus 6% because layers
don't divide evenly) and 0.8 GB, and the first one also the mmproj, the context for all parallel requests and 2 GB
more. That has to fit in 97% of the card. So 60 GB on 3x24 GB does not fit, even though 72 GB is more than 60, and
85.3 GB on one 96 GB card does. More parallel requests or a longer context need more room. The server is started
with every layer on the GPU; if its log shows any layer on the CPU, the run fails instead of running slowly.

### Destroy or stop when finished

- **Destroy when finished** (the default): the instance and its disk are deleted and billing ends. The app destroys
  it only after every uploaded image has its result on this PC; if any is missing, it stops the instance instead
  and says so, so nothing is lost. (A run that failed before it captioned anything is destroyed: there is
  nothing on it to keep.)
- **Stop when finished**: the GPU billing ends, but a stopped instance keeps billing for its disk, and may not start
  again if its GPU gets rented by someone else. Destroy it on vast.ai when you no longer need it.
- **Stop** during the run asks whether to destroy or stop the instance now.

### Safety stop and hour cap

The instance watches itself: it stops itself (the disk, with the captions, is kept) when the hour cap (6 h by
default, set before renting, counted by the instance's own clock from its start) passes, or 30 minutes after
captioning ended (finished or failed) without contact from the app, or 30 minutes after it started if the app
never uploaded the images. Captioning goes on when the app closes or your PC goes offline.

The first thing the instance does is check, a few times over about three minutes, that it can stop itself with
its own vast.ai key (`CONTAINER_API_KEY`). If it can't, it asks vast.ai to stop it right away and doesn't go on.
Only when the app sees that watchdog running does it start the setup (llama.cpp and the model download) and
upload the images. Until then a small helper on this PC destroys the instance if the app closes or crashes:
nothing of yours is on it yet. The app goes on only after that helper has confirmed it is watching, and later
that it has stood down; if either answer doesn't come, the instance is destroyed and nothing is uploaded. (The
few seconds between the rental and the helper's start are covered by the run record only: if the app dies
exactly then, **Server ▸ vast.ai runs…** finds the instance by its label at the next start.)

**Destroy** happens only when every uploaded image has a good caption on this PC and the window has written (or
deliberately kept) each one. Images that got an error instead of a caption are listed in the log, and the
instance is then stopped, not destroyed, so the run stays open until you decide. The same goes for a caption the
app could not write (a read-only or locked caption file): it is offered again by **Server ▸ vast.ai runs…**.

### Recovery

Open runs are kept in `%APPDATA%\RulzCaptioner\vast_runs.json`, written before the rental is made. When the app
starts with an open run (or from **Server ▸ vast.ai runs…**) it offers to **Download remaining captions now**
(starting the instance if it was stopped and still has captions to fetch), **Destroy** it, or **Leave it**, which
goes on to the next open run. A run another open window of the app is using is not offered; the log says so. Captions
that arrive this way are
written only where the caption file is still as it was when the run started; changed ones are kept and listed in
the log, and so are captions whose text in the window was changed but not saved yet. Images no longer in the
list are still written by path when their caption file is unchanged, and listed in the log. Each caption the
window has handled is noted (`vast_runs\<run>\applied.txt`), so a later recovery never writes it twice. An
instance restarted this way stops itself again 2 hours after it started, or 30 minutes after the last contact. A
run whose rental answer was unclear stays listed with its label until the instance is found; **Forget this run**
removes it, after you have checked the vast.ai console for that label yourself.

### Costs

What you pay vast.ai: the offer's $/h (the GPU plus the disk the app asks for: model + mmproj + twice the upload
+ 20 GB) for as long as the instance runs; traffic, billed per GB (offers over $0.02/GB are not listed), mostly
the model download; and the disk of a stopped instance until it is destroyed. The estimate in the list is rough:
download and load time from the offer's speed, plus a seconds-per-image figure per model.

## Tips
- Keep **Disable thinking** on (Settings ▸ Generation) for reasoning models like Qwen3.5/3.6 and Gemma 4, otherwise
  they spend the whole token budget thinking and return nothing.
- Prefix/suffix fields add a trigger word or fixed text to every generated caption. An empty reply or
  unfinished thinking counts as a failure, so a caption is never just the prefix.
- Images that share a name (`photo.png` and `photo.jpg`) share one caption file, `photo.txt`. The app warns
  when you add them: rename or remove one of each pair.
- A caption cut off by *Max new tokens* is still saved, with a warning in the log, and shows up under
  **Needs review**.
- The caption check uses no model: it reads the text only, so it is quick even on 20,000 captions, and it can
  be wrong. When a flagged caption is fine, select it and use **Edit ▸ Mark Selected as Checked**; the mark
  stays away until the caption changes.
- Undo only covers caption changes made in the app. If another program changed a caption file since, undo
  leaves that file alone and the status bar says so. Undo and redo are off while captioning runs.
- "Skip images that already have a caption" applies to *Caption All*; *Caption Selected* always overwrites.
- **Revise existing captions** (2.6.0, under the skip option; a switch in the new look): the model is shown each
  image's caption along with the image and corrects it. What is wrong for the image is changed; what is right stays
  in the same words, names and style words included. Use it when the old captions name things the model can't tell
  apart by itself. The caption prefix and suffix are taken off before it is handed over and put back on the reply.
  A trigger word in the prefix or suffix goes with them; any other stays in the caption, and the model is told to
  keep it. An image with no caption yet is captioned from scratch, and *Caption All* then takes every image
  (Skip is off), except a caption file that couldn't be read. It works the same on vast.ai. Undo brings the old
  captions back.
- Big folders are added in the background, so the window stays usable while they load. Images in subfolders
  stay grouped by folder.
- A caption is saved as a new file that then replaces the old one, so a full disk, a dropped network drive or
  a crash while saving leaves the old caption as it was. (When another program keeps the file open, it is
  written in place instead, as before.)
- If a caption file changes on disk while its image is being captioned (another program wrote it), the file is
  kept and the log says so. A caption file that can't be read is shown in red, skipped by *Caption All* when
  "skip existing" is on, and never replaced by a caption you haven't seen.
- Images you remove (or clear) during a run are skipped instead of captioned for nothing.
- If `settings.json` or `prompts.json` is broken (not valid JSON, a value of the wrong type or a number far too large, an
  entry that isn't a prompt), it is moved or copied aside as `settings.bad-<time>.json` / `prompts.bad-<time>.json` (so a
  hand edit gone wrong can be repaired) and the defaults, or the parts that were fine, are used. A file that
  can't be opened at all (another program has it locked) is left alone: the app doesn't save over it while it
  runs, and says so when you press OK in Settings or save a prompt.
- The log (View ▸ Log) shows llama-server output, useful if a model fails to load.
- When a captioning job that ran a minute or more ends (not one you stopped), the RulZ AI Tools Suite launcher shows a notification.

## Send to other RulZ apps

With the RulZ AI Tools Suite launcher installed, folders can come here from the Image Preparer, and a dataset folder can
go on to RulZ AI Trainer. The launcher always asks you first, and nothing is moved or copied by either app.

- **Receiving:** a folder sent by the Image Preparer is added to the list with its subfolders, like **Add Folder (with
  subfolders)**. The window comes forward and the status bar says what arrived and from whom, also when the folder held
  no images or all of them were in the list already. What is in the list, and any caption you are typing, stays. While
  a dialog or a menu is open the folder waits and is added when it is closed; captioning running does not hold it up,
  just as **Add Folder** works then too. A hand-over that cannot be used gives a message instead.
- **Sending:** after **Export dataset** the dialog has a **Send to RulZ AI Trainer** button beside **Show in Explorer**
  that sends the exported folder; it says so when captioning was still running or images failed, because the dataset
  may then be incomplete. **File > Send folder to RulZ AI Trainer...** sends the folder all listed images lie in (or
  under), saving open captions first. It is off, with the reason in its tooltip, while captioning runs, when the list
  is empty, or when the images are not in one folder (use **Export dataset** then). RulZ AI Trainer reads the whole
  folder, so you are asked first when it holds images that are not in the list or listed images have no caption.
- It only works while the launcher's `%APPDATA%\RulZ AI Tools Suite\send` folder exists (`RULZ_SEND_DIR` names another
  one, or blank for none); without it the button and menu entry are not shown and nothing is looked for. `rulz-receive.json`
  next to `main.py` tells the launcher this app can receive folders.

## Settings folder

Settings, the theme choice and saved prompts are stored in `%APPDATA%\RulzCaptioner`. Set the environment
variable `RULZ_CAPTIONER_DIR` to use another folder instead (for a portable setup or for testing with a fresh
profile).

## License

Open source under the [MIT License](LICENSE). llama.cpp, which you download separately, has its own MIT license.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
