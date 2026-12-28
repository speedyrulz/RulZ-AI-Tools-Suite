# Installation

## 1. Get the app

### With the launcher (easiest)

In the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher, click **Rulz Training Captioner** (under **Datasets**) and **Install**. The launcher installs Python if it's missing, makes the app's Python environment and installs **PySide6-Essentials** and **requests**. Under **Optional components**, **llama.cpp (CUDA 13 build)** (about 700 MB, ticked by default) is downloaded into the app's `llama.cpp` folder, so step 4 below is done for you. Untick it if you only use LM Studio, Ollama or vLLM.

Then click **Launch** and go on with step 3. The app is installed in `%LOCALAPPDATA%\Programs\RulZ AI Tools\Rulz Training Captioner` unless you chose another folder.

### Without the launcher

The app's folder is `apps\Rulz-Training-Captioner` inside the suite repository. Clone the repository:

```bash
git clone https://github.com/speedyrulz/RulZ-AI-Tools-Suite
cd RulZ-AI-Tools-Suite\apps\Rulz-Training-Captioner
```

(or use **Code ▸ Download ZIP** on the suite's GitHub page, unzip it anywhere and open `apps\Rulz-Training-Captioner`).

## 2. Run it

(Installed with the launcher? Use its **Launch** button instead.)

Double-click **`run.bat`**. On the first run it:

1. creates a `.venv` virtual environment,
2. installs **PySide6-Essentials** and **requests** from `requirements.txt`,
3. starts the app.

After that, `run.bat` just starts the app. If the first run was interrupted, run it again: it installs whatever is missing (before 2.8.4 you had to delete the `.venv` folder first).

You need Python 3.10 or newer on your `PATH` (<https://www.python.org/downloads/>, tick *Add python.exe to PATH*).

Prefer a terminal?

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

## 3. First launch: choose your look

The first time the app opens it asks whether you want the **dark** (black and red) or **light** look. The answer is remembered; change it any time with **View ▸ Light mode**.

![Choose your look dialog](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/Rulz-Training-Captioner/docs/screenshots/03-choose-your-look.png)

## 4. Get llama.cpp (for the built-in "managed" backend)

The app can start `llama-server.exe` for you. The launcher's **llama.cpp** component puts it in place; otherwise you supply the binaries:

1. Open the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and download **both**:
   - `llama-bXXXX-bin-win-cuda-13.x-x64.zip`
   - `cudart-llama-bin-win-cuda-13.x-x64.zip`

   Use the **CUDA 13** build for RTX 50-series cards; CUDA 12.4 builds work for older cards. No NVIDIA GPU? A Vulkan or CPU build also works, but untested and slower.
2. Create a folder named **`llama.cpp`** next to `main.py` and unzip **both** zips into it. The app finds `llama.cpp\llama-server.exe` automatically. (A `llama.cpp` folder beside the app's folder is used first, if there is one.)
3. To update later, unzip a newer build over the same folder.

Prefer to keep llama.cpp somewhere else, or already run LM Studio / Ollama? You can browse to any `llama-server.exe` in **Settings ▸ Backend**, or use an [external server](Training-Captioner-Models-and-Backends#using-an-external-server).

## 5. Get a model

See [Models and Backends](Training-Captioner-Models-and-Backends). In short: download a **vision** GGUF plus its **mmproj** file and point Settings at them.

## Where settings are stored

| File | Contents |
| --- | --- |
| `%APPDATA%\RulzCaptioner\settings.json` | all settings, theme choice, last folder, and any API keys or tokens you saved: **do not share this file** |
| `%APPDATA%\RulzCaptioner\prompts.json` | your saved prompts |
| `%APPDATA%\RulzCaptioner\restore\` | restore points: the captions from before runs and bulk changes (2.9.0) |
| `%APPDATA%\RulzCaptioner\marks.sqlite3` | which captions you marked as checked (2.11.0); the captions themselves are not in it |
| `%APPDATA%\RulzCaptioner\vast_runs.json` and `vast_runs\` | records and downloaded captions of your vast.ai runs |

Set the environment variable **`RULZ_CAPTIONER_DIR`** to use a different folder (portable installs, or testing with a clean profile). Delete the folder to reset everything, but first end any run listed under **Server ▸ vast.ai runs…**, or the app forgets an instance that may still be billing.

## Uninstalling

Uninstall it in the launcher (or delete the app folder), then delete `%APPDATA%\RulzCaptioner` if you don't want to keep your settings, prompts and restore points. Nothing else is installed system-wide. Favorite and ignored vast.ai machines stay in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`, which other RulZ apps share.
