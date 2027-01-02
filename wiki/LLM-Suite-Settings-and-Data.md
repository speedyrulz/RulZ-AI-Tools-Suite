# Settings and Data

## The Settings page

Open it with **Ctrl+5**. Changes are saved as you make them. Since **0.70.0** the section buttons at the top jump to a section.

![The Settings page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/llm-suite/screenshots/07-settings.png)

<details>
<summary>Every section and what it holds</summary>

| Section | What it holds |
| --- | --- |
| **Engine** | **llama.cpp folder**: the folder with `llama-server.exe` (empty = look in the usual places), with **Browse** and **Test** buttons, and the detected version and GPUs. The [llama.cpp updater](LLM-Suite-Building-the-Engine#update-from-the-app-0660) and the folder of the [Decensor](LLM-Suite-Loading-Models#decensor-0940) maps are here too. See [Building the Engine](LLM-Suite-Building-the-Engine). |
| **Basalt** | Installs, updates, checks and removes [Basalt](LLM-Suite-Basalt), the second engine for RTX 50-series cards, or takes a **Basalt folder** of your own (0.109.0+). |
| **Models** | The models folder, whether loading a model **unloads the previous one** (on by default), and **Check for model updates once a day** (off by default). See [Model Library](LLM-Suite-Model-Library). |
| **Default load settings** | Load settings used for models that have none of their own. They are saved half a second after a change (before 0.70.0 they needed **Save load defaults**). See [Loading Models](LLM-Suite-Loading-Models). |
| **New chats** | The default system prompt and sampling values (temperature, top P, top K, min P, repeat penalty).<br>The [Repetition and variety](LLM-Suite-Chat#repetition-and-variety) samplers and [thinking settings](LLM-Suite-Chat#thinking-mode).<br>**Expand reasoning blocks by default**, and **Keep reasoning open after the answer** (since 0.4.0).<br>Existing chats keep their own settings. |
| **Web tools** | **Let models search the web and read pages** (off by default), the search service (DuckDuckGo, Brave Search with your key, or SearXNG), **Let fetch_url open addresses on this PC or the local network** (off by default) and **Test**. See [Web search and fetch](LLM-Suite-MCP-Tools#web-search-and-fetch-0770) (0.77.0+). |
| **Python tool** | **Let models run Python** (off by default) and the **Time limit** (30 seconds). See [Python](LLM-Suite-MCP-Tools#python-0780) (0.78.0+). |
| **Document folders** | The embedding model, its GPU layers (0 = CPU), parts per message, **Most tokens they take**, **Also for OpenRouter chats**, the folders with their index state, and **Try a search**. See [Document folders](LLM-Suite-Chat#document-folders-0800) (0.80.0+). |
| **Voice** | Downloads of whisper.cpp, a speech model and the read-aloud models, or your own files; language, **Use the GPU** for dictation, read-aloud GPU layers and **Read new replies aloud**. See [Voice](LLM-Suite-Chat#voice-0810) (0.81.0+). |
| **Writing** | **Projects folder**: where your novel projects live, one folder per project (default `Documents\RulZ Novels`), with **Change…** and **Open folder**. See [Writing Mode](LLM-Suite-Writing-Mode). |
| **Fast resume** | **Save long chats to disk** (on by default), the **Size limit** (50 GB by default), the space used now and **Clear saved chats**. See [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680) (0.68.0+). |
| **Phone access** | **Let my phone connect** and its **Port** (7421 by default), the QR code and pairing code, **New pairing code**, and the phones connected right now. See [Writer for Android](Writer-Android-App). |
| **vast.ai machines** | The favorite and the ignored vast.ai machines, with **Remove favorite** and **Un-ignore**. The lists are shared with the other RulZ apps that rent on vast.ai. See [vast.ai](LLM-Suite-vast-ai#favorite-and-ignored-machines-0460). |
| **Appearance** | **Dark**, **Light** or **System**. The sun/moon button in the top bar switches between dark and light quickly.<br>**Minimize to system tray** and **Close to system tray** (both off by default); see [Running in the system tray](#running-in-the-system-tray).<br>**Notify when a long job ends** (0.103.0+, on by default); see [Notifications for long jobs](#notifications-for-long-jobs). |
| **Keyboard shortcuts** | See [Keyboard Shortcuts](LLM-Suite-Keyboard-Shortcuts). |
| **About** | The app version and a button that opens the data folder. |

</details>

Some settings live on the page they belong to rather than here.

<details>
<summary>Settings on other pages</summary>

- **MCP Tools page** — tool use on or off, tool approval, tool loading mode and budget, shortening old tool results. See [MCP Tools](LLM-Suite-MCP-Tools).
- **Developer page** — starting the server with the app, port, who can reach it, API key, CORS, loading models on request, idle unload, **Let the API server unload idle models to make room**, **Leave room for the answer**, **Answer any model name**, the default model and the [model rules](LLM-Suite-Local-API-Server#model-rules) (0.100.0+). See [Local API Server](LLM-Suite-Local-API-Server).
- **Reverse Engineering page** — the model and kit folder for RE sessions, recording, whether static-analysis tools run without asking, tool rounds, the tool budget and skills. See [Reverse Engineering](LLM-Suite-Reverse-Engineering#options).
- **vast.ai page** — the vast.ai key, the Hugging Face token, the llama.cpp build for instances, and the auto-stop limits. See [vast.ai](LLM-Suite-vast-ai).
- **OpenRouter page** — the OpenRouter key, the daily limit, the privacy switch and the models with their limits. See [OpenRouter](LLM-Suite-OpenRouter).
- **Chat settings panel** — system prompt, sampling, thinking, token probabilities, document folders, adapters, presets and structured output for the current chat, plus two app-wide choices: tool use on or off, and what to do when the context fills up. See [Chat](LLM-Suite-Chat).
- **Load panel and My Models** — per-model load settings, and per-model [settings per mode](LLM-Suite-Loading-Models#settings-per-mode). See [Loading Models](LLM-Suite-Loading-Models).

</details>

## Running in the system tray

Two switches under **Settings → Appearance** (both off by default) let the app keep running out of the way, with loaded models and the [Local API Server](LLM-Suite-Local-API-Server) still working:

- **Minimize to system tray** — minimizing hides the window from the taskbar and shows a RulZ LLM Suite icon in the notification area (by the clock).
- **Close to system tray** — the window's close button (**X**) hides the window to the tray instead of quitting.

<details>
<summary>While the window is hidden</summary>

- **Click** the tray icon to bring the window back. The icon disappears again once the window is showing.
- **Right-click** it for **Show RulZ LLM Suite** and **Quit**. **Quit** exits the app properly and stops any running models.
- Starting the app again (for example from the Start menu) also brings the hidden window back.
- Signing out of Windows or shutting down still closes the app normally.

If you turn both switches off while the window is hidden, it comes back by itself.

</details>

## Notifications for long jobs

*(0.103.0)* When a long job ends while the app's window is not in front, Windows shows one notification. A click brings the window back and opens the job. Turn it off with **Settings → Appearance → Notify when a long job ends**.

<details>
<summary>Which jobs, and what it says</summary>

It covers:

- writing and judging a dataset;
- a Reverse Engineering practice run;
- the load-settings benchmark (one notification for a whole queue) and the writing benchmark;
- judging in Compare and in the writing benchmark;
- Quantize;
- downloads (one notification when the whole queue is done);
- a new llama.cpp build.

You get none for a job you stopped yourself. The text has the job, the name of the run, model or file, and counts, never a prompt or a reply. If nothing appears, check that Windows allows notifications for RulZ LLM Suite and that **Do not disturb** is off.

</details>

## Where your data is stored

Almost everything the app saves is in `%APPDATA%\RulZ LLM Suite` (usually `C:\Users\<you>\AppData\Roaming\RulZ LLM Suite`). **Settings → About → Open** takes you there.

- **Some secrets are plain text.** The **API key** (Developer page), the phone **pairing code** (both in `settings.json`) and any tokens in `mcp.json` (`env` and `headers`) are not encrypted. Don't share these files or post them in an issue.
- **Back up** by copying the folder while the app is closed. The keys saved encrypted only open in the same Windows account.
- **Your models are not stored here.** They stay in your models folder, and the app never changes them except when you choose **Move to Recycle Bin** or **Download update** (the old file goes to the Recycle Bin once the new one is checked).
- **Reset the app's settings:** close the app and delete `settings.json`. Chats, presets and models are untouched.

<details>
<summary>Every file and folder</summary>

| File or folder | Contents |
| --- | --- |
| `settings.json` | App settings, including the Developer page's API server settings and the Reverse Engineering page's options |
| `model-defaults.json` | Saved load settings for individual models |
| `model-mode-defaults.json` | Saved settings per mode for individual models (load settings, sampling, system prompt) |
| `model-labels.json` | The [labels](LLM-Suite-Model-Library#labels-and-filters-0480) you gave your models: name, tags and colour (0.48.0+) |
| `gpu-order.json` | Which card is GPU0, GPU1 and so on (0.84.1+), see [GPU numbering](LLM-Suite-Building-the-Engine#gpu-numbering) |
| `benchmarks.json` | The runs of the [load-settings benchmark](LLM-Suite-Model-Library#benchmarking-load-settings), newest 100 |
| `adventures\` | Your [Adventure](LLM-Suite-Adventure-Mode) stories, one file each |
| `writing-bench\` | Runs and prompts of the [Writing benchmark](LLM-Suite-Writing-Mode#writing-benchmark) |
| `quality-measurements.json` | The results of [Measure quality](LLM-Suite-Model-Library#measure-quality) for quantized files |
| `model-sources.json`, `model-updates.json` | Which Hugging Face repository each model came from, and the last [update check](LLM-Suite-Model-Library#update-notices-0710) (0.71.0+) |
| `discover-downloads.json` | The downloads of [Discover](LLM-Suite-Model-Library#discover-and-download), so they can be resumed (0.65.0+) |
| `compare\` | [Compare](LLM-Suite-Chat#compare-two-models-side-by-side) sessions (0.67.0+) |
| `datasets\` | [Dataset](LLM-Suite-Datasets) runs (0.74.0+) |
| `prompts.json` | The [prompt library](LLM-Suite-Chat#prompt-library-0720) (0.72.0+) |
| `rag\` | The indexes of your [document folders](LLM-Suite-Chat#document-folders-0800), with the text of their parts (0.80.0+) |
| `basalt\` | [Basalt](LLM-Suite-Basalt), its Python and NVIDIA's cuBLAS library (0.109.0+); **Remove** in **Settings → Basalt** deletes it |
| `voice\` | Downloaded whisper.cpp builds and [voice](LLM-Suite-Chat#voice-0810) models (0.81.0+) |
| `expert-cache\` | Which experts the [automatic GPU cache](LLM-Suite-Loading-Models#automatic-gpu-cache-0690) held, per model (0.88.0+) |
| `prompt-cache\` | The long chats saved by [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680), readable text included; clear it in **Settings → Fast resume** (0.68.0+) |
| `presets.json` | Chat presets |
| `conversations\` | One JSON file per chat |
| `conversations-index.json` | A summary of each chat, so the chat list opens quickly; safe to delete, it is rebuilt |
| `folders.json` | The names of your chat folders |
| `folder-settings.json` | The [project settings](LLM-Suite-Chat#project-folders) of your chat folders (0.104.0+) |
| `mcp.json` | MCP server configuration |
| `re-data\` | Recorded [Reverse Engineering](LLM-Suite-Reverse-Engineering) sessions, one folder per chat (`api-<id>` for sessions from other apps) |
| `re-triage\` | [Function triage](LLM-Suite-Reverse-Engineering#function-triage): every function of each ranked program as REA decompiled it, one folder per program (0.111.0+). Folders of programs not ranked for 30 days are removed at start (0.115.0). Safe to delete; it is made again when needed |
| `re-practice\` | Work copies of practice-task programs; folders older than 30 days are removed at start (0.38.0+) |
| `re-batches.json` | [Batch runs](LLM-Suite-Reverse-Engineering#batch-runs) and their results (0.16.0+) |
| `remote.json`, `remote-models.json` | The [vast.ai](LLM-Suite-vast-ai) rentals and remote models (0.29.0+) |
| `remote-secrets.json` | A vast.ai key and Hugging Face token saved in the app, encrypted for your Windows account (0.29.0+) |
| `cloud.json`, `cloud-spend.json`, `cloud-catalog.json` | The [OpenRouter](LLM-Suite-OpenRouter) options and models, the spending record, and the saved model list (0.36.0+) |
| `cloud-secrets.json` | The OpenRouter key, encrypted for your Windows account (0.36.0+) |
| `web-secrets.json` | The Brave Search key of the [web tools](LLM-Suite-MCP-Tools#web-search-and-fetch-0770), encrypted for your Windows account (0.77.0+) |
| `ssh\` | The host keys of the rentals (0.29.0+) |
| `gguf-cache.json` | Cached model metadata; safe to delete, it is rebuilt on the next scan |
| `compile-cache\` | Compiled code of the app, so it starts faster (0.115.0+); safe to delete, it is made again at the next start |
| `running-pids.json` | Which `llama-server` processes the app started, so it can clean up after a crash |

</details>

<details>
<summary>What is kept somewhere else</summary>

- **vast.ai machines** (favorite and ignored): the lists are shared with the other RulZ apps. By default they live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`; the environment variable `RULZ_VAST_MACHINES_FILE` can point to another file.
- **Writing projects**: new ones are created in the Projects folder set under **Settings → Writing** (default `Documents\RulZ Novels`). **Open folder…** on the Writing page can open a project anywhere else.
- **Decensor maps**: in `%LOCALAPPDATA%\llama-decensor`, unless the environment variable `LLAMA_DECENSOR_CACHE` names another folder. **Settings → Engine** shows the folder.

</details>

<details>
<summary>Deleted, damaged and locked files</summary>

- Deleting a chat moves its file to the Recycle Bin, so a mistaken delete can be undone from Windows. If Windows cannot move it, the chat is kept.
- A file that is **damaged** (no longer valid JSON) is kept as `<name>.corrupt-<date and time>` next to it, and the app uses defaults in its place. Since 0.115.0 a message says so, with **Show file** to find the old one.
- If a file is **locked** by another program when the app starts, the app starts on defaults but won't overwrite that file; restart the app once the other program lets go of it.
  - The saved vast.ai and OpenRouter keys, the OpenRouter spending record, the list of where your models came from and chats are read again without a restart (0.115.0).
- **When you close the app** it first saves every chat, the reply being written and open text. If something could not be saved, it asks **Some text could not be saved. Close anyway?** (0.115.0).

</details>
