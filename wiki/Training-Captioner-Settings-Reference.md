# Settings Reference

Open with **Server ▸ Settings…** or `Ctrl+,`. Settings are saved to `%APPDATA%\RulzCaptioner\settings.json` (see [Installation](Training-Captioner-Installation#where-settings-are-stored)). Changing a managed-server setting (the llama.cpp part of the Backend tab, anything on the GPUs tab, or **Disable thinking** / **Thinking limit**) restarts the managed servers on the next caption run.

![Settings dialog](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/05-settings-light.png)

The picture is from an earlier version; there are three more tabs now: **Video clips**, **Caption check** and **vast.ai machines**.

## Backend tab

Whether the app runs llama.cpp itself or uses servers you run, and their settings.

<details>
<summary>More details</summary>

| Setting | Default | Notes |
| --- | --- | --- |
| **Managed llama.cpp / External** | Managed | Whether the app starts `llama-server` itself or uses servers you run. See [Models and Backends](Training-Captioner-Models-and-Backends) |
| **llama-server.exe** | auto-detected | Looked for in a `llama.cpp\` folder beside the app's folder, then in `llama.cpp\` next to `main.py`, then on `PATH`. The first one found is used |
| **Model (.gguf)** | – | The vision model |
| **Vision projector (mmproj)** | – | The matching mmproj file. Leave empty only for text-only models (they cannot see images) |
| **Context per request** | 4096 | Tokens per request. Multiplied by *Concurrent requests* for the server's total context |
| **GPU layers (-ngl)** | 99 | Layers placed on the GPU. 99 = all |
| **First port** | 8090 | First local port. Parallel mode uses this +1, +2 … for further GPUs. If one of them is already in use, the servers don't start and the app says which port |
| **Extra llama-server args** | – | Passed through unchanged, e.g. `--flash-attn on` |
| **Endpoint URLs** (external) | `http://127.0.0.1:1234/v1` | One base URL per line. Several URLs = captioned in parallel. Without `http://` or `https://`, a hosted address gets https and one on this PC or your network http (since 2.8.4) |
| **Model name** (external) | – | Needed by LM Studio and Ollama |
| **API key** (external) | – | Sent as a Bearer token if set |

</details>

## GPUs tab

| Setting | Default | Notes |
| --- | --- | --- |
| **GPU checkboxes** | none ticked | Cards to use (managed backend, NVIDIA only). With none ticked, one llama-server starts and picks the GPUs itself. See [Multi-GPU](Training-Captioner-Multi-GPU) |
| **Parallel / Split** | Parallel | One model copy per GPU, or one model across all ticked GPUs. See [Multi-GPU](Training-Captioner-Multi-GPU) |
| **Tensor split** | blank | Split mode only. Blank = automatic, or ratios like `16,16` |
| **Concurrent requests per server** | 1 | Images handled at once by each server (also applies per URL in external mode). Costs VRAM |

## Generation tab

| Setting | Default | Notes |
| --- | --- | --- |
| **Temperature** | 0.4 | Lower = more consistent, higher = more varied |
| **Max new tokens** | 400 | Upper limit on caption length. Roughly 0.75 words per token. A caption cut off at this limit is saved with a warning in the log |
| **Resize longest image side to (px)** | 1024 | Images are scaled down to this before sending. Smaller = faster and less VRAM; larger = more detail. Images are sent as JPEG, with see-through (transparent) parts filled in white; originals are never modified |
| **Collapse captions to a single line** | on | Joins line breaks and extra spaces in generated captions |
| **Disable thinking / reasoning** | on | Recommended. See [Thinking models](Training-Captioner-Models-and-Backends#thinking-models) |
| **Thinking limit** | 1024 tokens | Only active when thinking is enabled. Added on top of *Max new tokens*. `-1` = Unlimited: no token cap at all, only the context size limits the reply. The limit itself is enforced by the managed backend only |

## Video clips tab

Since 2.0.0. Needs ffmpeg and ffprobe on PATH. See [Video clips](Training-Captioner-Using-the-Grid#video-clips-200).

| Setting | Default | Notes |
| --- | --- | --- |
| **Frames per clip** | 4 | 1 to 8. Evenly spaced still frames sent together in one request |
| **Frame size (longest side, px)** | 768 | 256 to 4096. The smaller of this and *Resize longest image side to* is used |
| **Video system prompt** | built in | Used for clips instead of the main prompt and any folder prompt |
| **Video user message** | built in | As above |

**Use the default video prompt** puts both built-in texts back.

## Caption check tab

Since 1.6.0. See [Needs review](Training-Captioner-Using-the-Grid#needs-review-caption-check) for what each
check finds.

| Setting | Default | Notes |
| --- | --- | --- |
| One box per check | all on | Untick a check to stop it marking captions (for example *Much shorter or longer* on a set with deliberately mixed lengths) |
| **Flagged words** | empty | Comma-separated. A caption containing one as a whole word, in any case, is marked |
| **Required words** | empty | Since 1.11.0. Comma-separated. A caption that lacks one (whole words, any case; the prefix counts) is marked *missing word*. Placeholders work: `{trigger}` checks every caption has the trigger word |
| **Banned words** | empty | Since 1.11.0. Comma-separated. A caption containing one is marked *banned word*; **Edit ▸ Remove banned words** takes them out after a preview |
| **Training for** | Off | Since 2.10.0. **SDXL (77 tokens)**, **MGIT (256 tokens)** or **Custom**: a caption estimated to be longer is marked *too long* |

## vast.ai machines tab

Since 1.9.0. Lists your **Favorites** (machine, GPU, the $/hour seen, note, when added, which app added it) and your
**Ignored** machines, each with a **Remove favorite** or **Un-ignore** button that applies at once. The lists are
shared with the other RulZ apps that rent on vast.ai. See [Favorite and ignored machines](Training-Captioner-vast.ai#favorite-and-ignored-machines-190).

The vast.ai API key and the optional Hugging Face token are not on a Settings tab: they are set in the **Caption on
vast.ai** window and saved in `settings.json` as `vast_api_key` and `hf_token`. See [Caption on vast.ai](Training-Captioner-vast.ai).

## Main window options

These live in the left panel and toolbar rather than the dialog:

| Option | Where | Notes |
| --- | --- | --- |
| Second prompt, How | Left panel | Since 2.13.0. Off at first. See [Two prompts in one run](Training-Captioner-Prompts#two-prompts-in-one-run-2130) |
| Trigger word | Left panel ▸ Output | Since 1.11.0. Fills `{trigger}`. See [Placeholders](Training-Captioner-Prompts#placeholders-1110) |
| Caption prefix / suffix | Left panel ▸ Output | Added to every generated caption. See [Prompts](Training-Captioner-Prompts#prefix-and-suffix) |
| Skip images that already have a caption | Left panel ▸ Output | Applies to **Caption All** only |
| Revise existing captions | Left panel ▸ Output | Since 2.6.0. The model corrects each image's caption instead of writing a new one; *Skip* is off meanwhile. See [Using the grid](Training-Captioner-Using-the-Grid) |
| Light mode | **View ▸ Light mode** | Dark is the default |
| Log | **View ▸ Log** | llama-server output and any captioning errors |
| Thumbnail size | Toolbar slider | Remembered |
| Show / Search / Sort | Toolbar | Not remembered |
| Look (2.4.0) | Toolbar ▸ **Try the new UI**; in the new look **Settings ▸ Look** | The new look is a preview. **Page size** 75 to 110 % (90 % at first). See [The new look](Training-Captioner-Using-the-Grid#the-new-look-240-preview) |

## Menus

| Menu | Items |
| --- | --- |
| **File** | Add Images, Add Folder, Add Folder (with subfolders), Export dataset, Send folder to RulZ AI Trainer (only with the launcher installed), Remove Selected, Clear List, Exit |
| **Edit** | Undo, Redo, Find and Replace, Add Text to Captions, Remove banned words (1.11.0), Mark as checked and Remove checked mark (2.11.0) |
| **Captions** | Caption All, Caption Selected, Re-caption flagged (1.11.0), Stop, Review last run and Restore points (2.9.0), Compare prompts (1.13.0), Folder settings (1.13.0) |
| **Server** | Start Servers, Stop Servers, Settings, then (since 1.8.0) Caption on vast.ai and vast.ai runs, and (since 1.9.0) Favorite this vast.ai machine and Ignore this vast.ai machine. See [Caption on vast.ai](Training-Captioner-vast.ai) |
| **View** | Preview, Tags and words, Log, Light mode |

## Environment variables

| Variable | Effect |
| --- | --- |
| `RULZ_CAPTIONER_DIR` | Store settings, prompts and the vast.ai run records in this folder instead of `%APPDATA%\RulzCaptioner` |
| `VAST_API_KEY` | The vast.ai API key, instead of saving it in the app |
| `RULZ_SEND_DIR` | Another folder for Send to; blank turns it off |
| `RULZ_EVENTS_DIR` | Another folder for the job notes the launcher turns into notifications |
| `RULZ_VAST_MACHINES_FILE` | Another file for the shared favorite and ignored machines |
| `RULZ_BACKGROUND` | `1`, `true`, `yes` or `on`: the window opens minimized without taking the focus (for tests by a coding agent) |

## Resetting

Close the app and delete `%APPDATA%\RulzCaptioner\settings.json` (settings) and/or `prompts.json` (prompts; the four defaults come back). Your datasets and `.txt` files are never touched.
