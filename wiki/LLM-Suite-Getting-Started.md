# Getting Started

This page takes you from nothing to a model answering in the chat.

## What you need

- **Windows 10 or 11, 64-bit.**
- **A llama.cpp build that includes `llama-server.exe`.** RulZ does not bundle an engine; it runs yours. Two ways to get one:
  - build it yourself: see [Building the Engine](LLM-Suite-Building-the-Engine);
  - download a prebuilt Windows release from the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases), unzip it, and point RulZ at the folder.
- **One or more GGUF model files** in a folder. The default folder is `C:\LLM`; you can change it.
- With an RTX 50-series card you can also use [Basalt](LLM-Suite-Basalt), a second engine the app installs for you, with model files of its own.
- **An NVIDIA GPU is strongly recommended.** Models also run on the CPU, but much more slowly.

## Install

### Option 1: the installer

1. Open the [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases), find the newest **RulZ LLM Suite** release (its tag starts with `llm-suite-v`), and download `RulZ-LLM-Suite-Setup-<version>.exe`.
2. Run it. It installs for your user account and lets you pick the install folder.

The RulZ AI Tools Suite launcher can also install and update it for you; see [Installing and Updating Apps](Installing-and-Updating-Apps).

The installer is **not code-signed**, so Windows SmartScreen shows an "unrecognized app" warning the first time. Choose **More info → Run anyway**.

### Option 2: from source

Install [Node.js](https://nodejs.org) 22.12 or newer, then in the app's folder (`apps\rulz-llm-suite` in a clone of the suite repository):

```
install.bat     # installs dependencies, downloads Electron and builds the app
run.bat         # starts the app
```

`run.bat build` rebuilds before starting; `run.bat dev` starts with hot reload. See [Development](LLM-Suite-Development) for more.

## First launch

1. **Choose your look.** A dialog asks for Dark or Light; dark is preselected. You can change it any time with the sun/moon button in the top bar or in **Settings → Appearance**.
2. **Check the engine.** Open **Settings** (Ctrl+5). Under **Engine** you should see your `llama-server` version and your GPUs.
   - If it says *not available*, set the folder that contains `llama-server.exe` and press **Test**.
   - After that folder (or with none set), the app also looks in its default search places: the `build-cuda` and `build` folders of a llama.cpp checkout at `C:\coding\llama.cpp` (`bin\Release`, then `bin`).
   - If yours is somewhere else, set the folder here. See [Building the Engine](LLM-Suite-Building-the-Engine#telling-rulz-where-it-is).
3. **Check the models folder.** Under **Settings → Models**, or on the **My Models** page, make sure the folder is the one that holds your `.gguf` files. Changing it rescans immediately.
   - **No models yet?** The chat, **My Models** and the model picker then show **Find a model to download**, which opens [Discover](LLM-Suite-Model-Library#discover-and-download).

![My Models page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/my-models.png)

## Load a model and chat

1. Press **Ctrl+L** (or click the model box in the top bar).
2. Pick a model on the left. The defaults are sensible: an 8K context, and GPU offload and flash attention on *Auto*. The panel shows a memory estimate so you can see whether it will fit.
3. Click **Load model**. A progress bar in the top bar follows the load. If something goes wrong, the small file icon next to it opens the live server log.
4. Type a message and press **Enter**.

![Loading a model](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-llm-suite/docs/screenshots/load-model.png)

Good to know:

- If you pick a model and send a message without loading it first, RulZ loads it for you with its saved settings. A message sent while the model is still loading waits for it.
- Turn on **Save as this model's default settings** (called Remember settings for this model before 0.70.0) to keep the settings you chose for next time. See [Loading Models](LLM-Suite-Loading-Models) for every option.
- By default, loading a second model unloads the first. You can change that in **Settings → Models**.

## Where to go next

- [Chat](LLM-Suite-Chat) — everything the chat window can do.
- [MCP Tools](LLM-Suite-MCP-Tools) — let the model use tools.
- [Local API Server](LLM-Suite-Local-API-Server) — use your models from other programs.
- [Troubleshooting](LLM-Suite-Troubleshooting) — if something did not work.
