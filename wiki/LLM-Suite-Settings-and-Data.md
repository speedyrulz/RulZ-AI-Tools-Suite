# Settings and Data

## The Settings page

Every setting, section by section: the engine, models, default load settings, new chats, appearance and more. Open it with **Ctrl+5**. Changes are saved as you make them. Since **0.70.0** the **On this page** links at the top jump to a section.

<details>
<summary>More details</summary>

Open it with **Ctrl+5**.

![The Settings page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/llm-suite/screenshots/07-settings.png)

| Section | What it holds |
| --- | --- |
| **Engine** | **llama.cpp folder**: the folder with `llama-server.exe` (empty = look in the usual places), with **Browse** and **Test** buttons, and the detected version and GPUs. See [Building the Engine](LLM-Suite-Building-the-Engine). |
| **Models** | The models folder, and whether loading a model **unloads the previous one** (on by default). See [Model Library](LLM-Suite-Model-Library). |
| **Default load settings** | Load settings used for models that have none of their own. They are saved half a second after a change (before 0.70.0 they needed **Save load defaults**). See [Loading Models](LLM-Suite-Loading-Models). |
| **New chats** | The default system prompt, sampling values (temperature, top P, top K, min P, repeat penalty), the [Repetition and variety](LLM-Suite-Chat#repetition-and-variety) samplers and [thinking settings](LLM-Suite-Chat#thinking-mode) for new chats, whether reasoning blocks start expanded, and whether they stay open after the answer starts (**Keep reasoning open after the answer**, since 0.4.0). Existing chats keep their own settings. |
| **Web tools** | **Let models search the web and read pages** (off by default), the search service (DuckDuckGo, Brave Search with your key, or SearXNG), **Allow addresses on this PC and the local network** and **Test**. See [Web search and fetch](LLM-Suite-MCP-Tools#web-search-and-fetch-0770) (0.77.0+). |
| **Python tool** | **Let models run Python** (off by default) and the **Time limit** (30 seconds). See [Python](LLM-Suite-MCP-Tools#python-0780) (0.78.0+). |
| **Document folders** | The embedding model, its GPU layers (0 = CPU), parts per message, their token budget, **Also for OpenRouter chats**, the folders with their index state, and **Try a search**. See [Document folders](LLM-Suite-Chat#document-folders-0800) (0.80.0+). |
| **Voice** | Downloads of whisper.cpp, a speech model and the read-aloud models, or your own files; language, **Use the GPU** for dictation, read-aloud GPU layers and **Read new replies aloud**. See [Voice](LLM-Suite-Chat#voice-0810) (0.81.0+). |
| **Writing** | **Projects folder**: where your novel projects live, one folder per project (default `Documents\RulZ Novels`), with **Change…** and **Open folder**. See [Writing Mode](LLM-Suite-Writing-Mode). |
| **Fast resume** | **Save long chats to disk** (on by default), the **Size limit** (50 GB by default), the space used now and **Clear saved chats**. See [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680) (0.68.0+). |
| **Phone access** | **Let my phone connect** and its **Port** (7421 by default), the QR code and pairing code, **New pairing code**, and the phones connected right now. See [Writer for Android](Writer-Android-App). |
| **vast.ai machines** | The favorite and the ignored vast.ai machines, with **Remove favorite** and **Un-ignore**. The lists are shared with the other RulZ apps that rent on vast.ai. See [vast.ai](LLM-Suite-vast-ai#favorite-and-ignored-machines-0460). |
| **Appearance** | **Dark**, **Light** or **System**. The sun/moon button in the top bar switches between dark and light quickly. Also **Minimize to system tray** and **Close to system tray** (both off by default); see [Running in the system tray](#running-in-the-system-tray). **Notify when a long job ends** (0.103.0, on by default); see [Notifications for long jobs](#notifications-for-long-jobs). |
| **Keyboard shortcuts** | See [Keyboard Shortcuts](LLM-Suite-Keyboard-Shortcuts). |
| **About** | The app version and a button that opens the data folder. |

Some settings live on the page they belong to rather than here:

- **MCP Tools page** — tool use on or off, tool approval, tool loading mode and budget, shortening old tool results. See [MCP Tools](LLM-Suite-MCP-Tools).
- **Developer page** — starting the server with the app, port, who can reach it, API key, CORS, idle unload, **Answer any model name** and the default model. See [Local API Server](LLM-Suite-Local-API-Server).
- **Reverse Engineering page** — the model and kit folder for RE sessions, recording, which tools run without asking, tool rounds and the tool budget. See [Reverse Engineering](LLM-Suite-Reverse-Engineering#options).
- **vast.ai page** — the vast.ai key, the Hugging Face token, the llama.cpp build for instances, and the auto-stop limits. See [vast.ai](LLM-Suite-vast-ai).
- **OpenRouter page** — the OpenRouter key, the daily limit, the privacy switch and the models with their limits. See [OpenRouter](LLM-Suite-OpenRouter).
- **Chat settings panel** — system prompt, sampling, thinking, presets and structured output for the current chat, plus two app-wide choices: tool use on or off, and what to do when the context fills up. See [Chat](LLM-Suite-Chat).
- **Load panel and My Models** — per-model load settings, and per-model [settings per mode](LLM-Suite-Loading-Models#settings-per-mode). See [Loading Models](LLM-Suite-Loading-Models).

</details>

## Running in the system tray

Two switches let the app keep running in the tray, with its models and API server still working.

<details>
<summary>More details</summary>

Two switches under **Settings → Appearance** let the app keep running out of the way, with loaded models and the [Local API Server](LLM-Suite-Local-API-Server) still working:

- **Minimize to system tray** — minimizing hides the window from the taskbar and shows a RulZ LLM Suite icon in the notification area (by the clock).
- **Close to system tray** — the window's close button (**X**) hides the window to the tray instead of quitting.

While the window is hidden:

- **Click** the tray icon to bring the window back. The icon disappears again once the window is showing.
- **Right-click** it for **Show RulZ LLM Suite** and **Quit**. **Quit** exits the app properly and stops any running models.
- Starting the app again (for example from the Start menu) also brings the hidden window back.
- Signing out of Windows or shutting down still closes the app normally.

If you turn both switches off while the window is hidden, it comes back by itself.

## Notifications for long jobs

*(0.103.0)* When a long job ends while the app's window is not in front, Windows shows one notification. A click brings the window back and opens the job. Turn it off with **Settings → Appearance → Notify when a long job ends**.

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

Everything the app saves is in `%APPDATA%\RulZ LLM Suite`. **Settings → About → Open** takes you there.

<details>
<summary>More details</summary>

Everything the app saves is in `%APPDATA%\RulZ LLM Suite` (usually `C:\Users\<you>\AppData\Roaming\RulZ LLM Suite`). **Settings → About → Open** takes you there.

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
| `prompt-cache\` | The long chats saved by [Fast resume](LLM-Suite-Loading-Models#fast-resume-0680), readable text included; clear it in **Settings → Fast resume** (0.68.0+) |
| `presets.json` | Chat presets |
| `conversations\` | One JSON file per chat |
| `conversations-index.json` | A summary of each chat, so the chat list opens quickly; safe to delete, it is rebuilt |
| `folders.json` | The names of your chat folders |
| `mcp.json` | MCP server configuration |
| `re-data\` | Recorded [Reverse Engineering](LLM-Suite-Reverse-Engineering) sessions, one folder per chat (`api-<id>` for sessions from other apps) |
| `re-practice\` | Work copies of practice-task programs; folders older than 30 days are removed at start (0.38.0+) |
| `re-batches.json` | [Batch runs](LLM-Suite-Reverse-Engineering#batch-runs) and their results (0.16.0+) |
| `remote.json`, `remote-models.json` | The [vast.ai](LLM-Suite-vast-ai) rentals and remote models (0.29.0+) |
| `remote-secrets.json` | A vast.ai key and Hugging Face token saved in the app, encrypted for your Windows account (0.29.0+) |
| `cloud.json`, `cloud-spend.json`, `cloud-catalog.json` | The [OpenRouter](LLM-Suite-OpenRouter) options and models, the spending record, and the saved model list (0.36.0+) |
| `cloud-secrets.json` | The OpenRouter key, encrypted for your Windows account (0.36.0+) |
| `ssh\` | The host keys of the rentals (0.29.0+) |
| `gguf-cache.json` | Cached model metadata; safe to delete, it is rebuilt on the next scan |
| `running-pids.json` | Which `llama-server` processes the app started, so it can clean up after a crash |

Your **models are not stored here**; they stay in your models folder, and the app never changes them except when you choose **Move to Recycle Bin**.

Things to know:

- **Back up** by copying the folder while the app is closed.
- The **API key** (Developer page), the phone **pairing code** (both in `settings.json`) and any tokens in `mcp.json` (`env` and `headers`) are stored as **plain text**. Don't share these files or post them in an issue.
- The favorite and ignored **vast.ai machines** are not in this folder: the lists are shared with the other RulZ apps and by default live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json` (the environment variable `RULZ_VAST_MACHINES_FILE` can point to another file).
- Your **Writing projects** are not here: new ones are created in the Projects folder set under **Settings → Writing** (default `Documents\RulZ Novels`), and **Open folder…** on the Writing page can open a project anywhere else.
- Deleting a chat moves its file to the Recycle Bin, so a mistaken delete can be undone from Windows.
- A file that is **damaged** (no longer valid JSON) is kept as `<name>.corrupt-<date and time>` next to it, and the app uses defaults in its place. If a file is **locked** by another program when the app starts, the app starts on defaults but won't overwrite that file; restart the app once the other program lets go of it.
- To **reset the app's settings**, close it and delete `settings.json`. Chats, presets and models are untouched.

</details>
