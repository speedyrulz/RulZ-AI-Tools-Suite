# Rulz Training Captioner

A Windows desktop app for captioning image datasets (LoRA / fine-tune training data) with a **local vision LLM**. Nothing is uploaded anywhere: the model runs on your own GPU(s). Since 1.8.0 you can also rent a GPU on vast.ai for one job with [Caption on vast.ai](Training-Captioner-vast.ai) (then the images are uploaded to that instance).

![Caption grid, dark theme](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/01-main-dark.png)

## What it does

- Load images or whole folders, shown as a **thumbnail grid with an editable caption box under every image**.
- Captions are stored as `.txt` files next to each image (`photo.png` → `photo.txt`), the format trainers like kohya_ss, OneTrainer, ai-toolkit and SimpleTuner expect.
- Edit any caption by hand; the `.txt` file is created or updated when you click away from the box.
- Caption everything (or a selection) with a vision model through **llama.cpp**, or any OpenAI-compatible server.
- Save your own **system prompts** for different caption styles, with placeholders for each image's folder, file name and trigger word.
- A **caption check** marks captions that look wrong, miss a required word or contain a banned one, and re-captions just those.
- **Multi-GPU**: split one big model across cards, or run one copy per card and caption images in parallel.
- Dark theme (default) and light theme.

## Start here

| If you want to… | Read |
| --- | --- |
| Install and run the app | [Installation](Training-Captioner-Installation) |
| Caption your first folder | [Quick Start](Training-Captioner-Quick-Start) |
| Learn the grid, editing and shortcuts | [Using the Grid](Training-Captioner-Using-the-Grid) |
| Write and save caption prompts | [Prompts](Training-Captioner-Prompts) |
| Pick a model and set up llama.cpp | [Models and Backends](Training-Captioner-Models-and-Backends) |
| Use two or more GPUs | [Multi-GPU](Training-Captioner-Multi-GPU) |
| Caption on a rented vast.ai GPU | [Caption on vast.ai](Training-Captioner-vast.ai) |
| Look up every setting | [Settings Reference](Training-Captioner-Settings-Reference) |
| Fix a problem | [Troubleshooting](Training-Captioner-Troubleshooting) |

## Requirements

- Windows 10/11 and Python 3.10+ (the launcher installs it if it's missing)
- An NVIDIA GPU is recommended (CUDA builds of llama.cpp are what the app is tested with)
- A vision-capable GGUF model **and its mmproj file**, or a running OpenAI-compatible server

## Recent versions

| Version | What changed |
| --- | --- |
| 2.8.1 | **Faster with big lists.** The window no longer freezes for seconds after each caption while **Tags and words** is open, and saving a caption no longer goes through the whole list to count the video clips. **Compare prompts** reads its images once, typing a name in **Export dataset** no longer works the plan out again for every letter, and **Folder settings** opens at once with hundreds of folders. Closed windows such as Settings give their memory back. vast.ai: images are prepared several at a time, so less rented time goes by before captioning starts, and the list of runs no longer grows with the image list of every finished run. |
| 2.8.0 | **Fixes from an audit** (68 bugs). Undo and Redo work again after a captioning run or a failed server start, and a run stays one undo step while you type. Text you typed is kept when its caption file can't be written, and Undo brings back a caption another program wrote meanwhile. **Remove banned words** leaves the rest of the caption alone. A server that stops near the end of a job no longer costs its last images. New look: **Apply** in Settings saves only what is in the panel, and changing Page size no longer closes the app. vast.ai: runs with thinking on start on one GPU, **Destroy** chosen while a run ends is carried out, every open run can be reached, and a second window leaves the first one's run alone. |
| 2.7.0 | **A workflow step without the window.** The workflows of the coming RulZ AI Studio can caption a folder in the background with llama-server: `{trigger}` in the prompt is filled in, a caption you corrected is kept as you wrote it, and a caption the check flags is written once more. The window's word lists and folder settings are not used. Nothing changes in the window, and there is nothing new to use until the workflow screens come. |
| 2.6.0 | **Revise existing captions** (after Fizgig): a tick under *Skip images that already have a caption*. The model is shown each image's caption as well as the image and corrects it: what is wrong is changed, what is right stays in the same words, names and style words included. An image with no caption is captioned from scratch. Works on vast.ai too, and Undo brings the old captions back. See [Using the grid](Training-Captioner-Using-the-Grid). |
| 2.5.0 | Testing without interrupting you, for Send to as well: a folder sent by an app a coding agent is testing is added without the window coming in front of your work. A send of your own brings the window forward as before. |
| 2.4.0 | **A preview of the new RulZ look.** Click **Try the new UI** at the right end of the toolbar; **Settings > Back to the old UI** goes back, live, keeping the list, the selection, the prompt and a running job. One screen with a rail (the running ring, Tags and words, Log, Help, light or dark, Settings), no menu bar: the header has Add, Export, vast.ai and **Caption all** (Stop while a job runs), the command bar has the filter as chips with counts, Search, Thumbnails and Edit, and a selection bar shows while images are selected. Activity, Settings, the log and the tags open as side panels. Page size 75 to 110 % (90 % at first). Preview gets Previous, Next and Save and next buttons. The old look is unchanged. See [The new look](Training-Captioner-Using-the-Grid#the-new-look-240-preview). |
| 2.3.0 | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| 2.2.0 | **Send to.** Takes a folder sent by the Image Preparer, and hands a dataset folder to RulZ AI Trainer: after **Export dataset**, or with **File > Send folder to RulZ AI Trainer...**. It asks first when the folder holds images that are not in the list or images without a caption. Needs launcher 1.44.0 or newer. See [Send to](Settings-and-Launcher-Updates#send-to). Adding a folder no longer goes round when a junction (folder link) inside it leads back to a parent folder. |
| 2.1.0 | **The launcher tells you when a captioning job ends** (launcher 1.43.0 or newer), here or on vast.ai, with how many captions were saved and how many failed. A job you stopped is not reported. See [Job notifications](Settings-and-Launcher-Updates#job-notifications). |
| 2.0.0 | **Video clips:** `.mp4 .mov .webm .mkv .avi .m4v` files are listed and captioned next to images; the caption for `clip.mp4` is `clip.txt`. Evenly spaced frames (default 4) go to the model in one request, with their own video prompt in **Settings ▸ Video clips**. Needs ffmpeg and ffprobe on PATH. Export copies clips; Compare and vast.ai leave them out. See [Video clips](Training-Captioner-Using-the-Grid#video-clips-200). |
| 1.14.0 | **File ▸ Export dataset:** copy captioned images and their captions into a new dataset folder, by default in RulZ Trainer's datasets folder; all or selected images, uncaptioned (and optionally flagged) ones left out, repeat counts per folder as `N_name` folders, optional `metadata.jsonl`. Originals are never changed. See [Export dataset](Training-Captioner-Using-the-Grid#export-dataset-1140). |
| 1.13.0 | **Captions ▸ Folder settings:** a folder (and its subfolders) can have its own system prompt, user message, caption prefix, suffix and trigger word, kept in the app's settings; used for local and vast.ai captioning, Preview and the caption check. **Captions ▸ Compare prompts:** run 2-3 prompts or tries on 1-4 selected images side by side and keep one caption per image, as one undo step. See [Prompts](Training-Captioner-Prompts#folder-settings-1130). |
| 1.12.0 | **Large preview:** `Space` or a double-click on a thumbnail opens the image at full size beside its caption; `Page Down` / `Page Up` step through the shown images, `Ctrl+Enter` saves and moves on, `Esc` closes. **View ▸ Tags and words** lists every tag or word with how many captions use it: click one to filter the grid, **Rename…** and **Delete…** change it everywhere after a preview, as one undo step. See [Using the Grid](Training-Captioner-Using-the-Grid#large-preview-1120). |
| 1.11.0 | **Prompt placeholders:** `{folder}`, `{filename}` and `{trigger}` in the prompts, the prefix and suffix, and the required words are filled in for each image, also on vast.ai; a new **Trigger word** field and a **Preview** button show the text one image gets. **Captions ▸ Re-caption flagged** re-captions only the images the caption check marks, with a prompt and token limit for that run. **Caption rules:** **Required words** and **Banned words** in Settings ▸ Caption check, and **Edit ▸ Remove banned words** takes banned words out after a preview, as one undo step. See [Prompts](Training-Captioner-Prompts#placeholders-1110) and [Using the Grid](Training-Captioner-Using-the-Grid#needs-review-caption-check). |
| 1.10.1 | The shared vast.ai machine lists (favorite and ignored machines) are safer when several RulZ apps save at once: an app that finds an old, abandoned lock no longer removes a lock another app has just taken, so a starred or ignored machine is not lost. |
| 1.10.0 | Fixes from an audit. **Caption on vast.ai:** runs no longer fail at random right at the start (the app and its safety helper could not swap their shared marker file while the other side read it); **Stop** now ends a running upload at once; a search that finishes after you changed the model, context, slots or image choice no longer fills the offer list; a locked local results file no longer makes the app download everything again and miss later captions; recovering a run whose instance is gone keeps it listed until its captions are written; Cancel before renting rents nothing. **Captions:** Find and Replace, Add Text and Clear captions leave alone a caption file another program changed, one that can't be read, and one that got a new caption while the edit was saving, and say which; big edits show a progress window; adding "a " no longer counts "apple" as already starting with it. **Settings:** the GPU choice is kept when the GPUs can't be listed, the Hugging Face token is not saved after Cancel, and a settings file that can't be saved no longer stops the app from closing its servers. |
| 1.9.2 | No change to how the app works: a code note about the pinned llama.cpp build (`b12407`) now says it was run live with the 16 GB model, as the README and [Caption on vast.ai](Training-Captioner-vast.ai) do. |
| 1.9.1 | **Caption on vast.ai fix:** only machines with an x64 CPU are offered. An ARM machine (such as GH200) could be rented before, and the run failed with `llama-server ... Exec format error`. |
| 1.9.0 | **Favorite and ignored vast.ai machines.** Star a machine to list it first, or ignore it to hide it from every later search. The lists are shared with the other RulZ apps that rent on vast.ai. |
| 1.8.0 | **Caption on vast.ai** (Server menu): rent a vast.ai GPU, download a recommended uncensored vision model (one pick per VRAM level, 16-96 GB), upload the images, caption them there and get the captions back as they finish, then destroy or stop the instance. Only offers the model fits on without offloading are listed; a safety stop on the instance and recovery of open runs (**Server ▸ vast.ai runs**). See [Caption on vast.ai](Training-Captioner-vast.ai) |
| 1.7.0 | New look: the same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, captions. |
| 1.6.0 | **Caption check**: captions that look wrong (cut off, refusals, chat text, "This image shows…", markdown or model tokens, repeats, odd lengths, duplicates, your flagged words) get an amber **!** and a short reason on their card, with a **Needs review** filter (and **Failed**); **Edit ▸ Find and Replace** (`Ctrl+H`) and **Add Text to Captions** change many captions at once; **undo and redo** (`Ctrl+Z` / `Ctrl+Y`) of caption changes, a whole captioning run as one step. See [Using the Grid](Training-Captioner-Using-the-Grid#needs-review-caption-check) |
| 1.5.0 | What you type in a caption box is no longer erased when the card updates (its thumbnail loading, its status dot); clicking into a box without typing no longer rewrites the file or throws away the model's new caption; captions are saved as a new file that replaces the old one, so a full disk or a crash never leaves a caption empty; a caption file another program changes during a run is kept; a caption file that can't be read is shown in red and never replaced unseen; images removed during a run are skipped; CMYK JPEGs are sent with the right colours; local servers work behind a system proxy; Stop during a server start is no longer missed; a broken `settings.json` or `prompts.json` is kept as a `.bad` copy instead of stopping the app or losing your prompts; Notepad "Unicode" caption files read correctly; clearing thousands of captions, and starting and finishing big runs, is much faster; search waits until you pause typing |

<details>
<summary>Older versions</summary>

| Version | What changed |
| --- | --- |
| 1.4.0 | Big folders are added in the background, so the window stays usable, and new datasets (no captions yet) load about three times faster; images in subfolders stay grouped by folder; the blue "being captioned" dot now shows; a caption that can't be saved counts as failed; the GPUs tab shows *no GPU ticked* when none is saved instead of showing every GPU ticked; Stop Servers frees the GPU almost instantly; a reply that takes the full 15 minutes is no longer retried three times; smoother scrolling with long captions and less memory for thumbnails |
| 1.3.0 | A caption is never saved as just your prefix: an empty reply or unfinished thinking now counts as a failure, and a caption cut off by *Max new tokens* is saved with a warning; GPU numbers now match `nvidia-smi` on mixed cards; if one server stops responding the others finish its images; the servers close with the app even if it crashes; a port that's already in use is reported before starting; Start/Stop Servers can't break a running job; very large PNG, TIFF and WebP pictures load; a warning when two images would share one caption file (`photo.png` + `photo.jpg`); smoother thumbnails; *Thinking limit: Unlimited* really has no token cap |
| 1.2.0 | Faster captioning (pictures are shrunk while they load and the next one is prepared while the model works); busy-server errors are retried; a caption you type during Caption All is no longer overwritten; Start Servers with the same settings doesn't reload the model. |
| 1.1.0 | Light mode (white and red) next to the dark look, switched with **View ▸ Light mode**; the first start asks which look you want; the `RULZ_CAPTIONER_DIR` environment variable keeps settings and prompts in another folder. |

</details>

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/Rulz-Training-Captioner>
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/Rulz-Training-Captioner/LOGO-NOTICE.md)).
