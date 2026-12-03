# RulZ Model Library

A local web app that lists the AI model files on your PC across Windows and WSL, reads their headers, hashes them in
the background, finds duplicates and damaged copies, identifies files on Civitai and in the Hugging Face cache, and
links LoRAs to the RulZ AI Trainer run that produced them.

**Version 0.1.0 never changes files on disk.** It only reads your model folders and writes to its own data folder. Its
only file actions are **Open folder** and **Copy path**. Rename, move, and delete are planned for a future release.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install it is
through the suite's launcher. Guide: [the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Library).

![The library: every model file with its kind, base model, hash state and training run](docs/screenshots/01-library.png)

| Duplicates | Problems | Settings |
| --- | --- | --- |
| ![Duplicates](docs/screenshots/02-duplicates.png) | ![Problems](docs/screenshots/03-problems.png) | ![Settings](docs/screenshots/04-settings.png) |

## Quick start

### With the RulZ AI Tools Suite launcher

Open *RulZ Model Library* in the launcher and click **Install**. It sets up a Python environment (`.venv`) and installs
NiceGUI. Then click **Launch**: a console window opens and the app opens in your browser. Closing the console stops it.

### Windows

Double-click **`start-windows.bat`**.

The first run creates a virtual environment (`.venv`) and installs the dependencies. After that the app opens in your
browser at <http://localhost:8785>. You need Python 3.10 or newer (<https://www.python.org/downloads/>, tick "Add
python.exe to PATH" during install).

### WSL / Ubuntu

```bash
cd "/mnt/c/path/to/RulZ-Model-Library"
./start-linux.sh
```

The first run creates `.venv-linux` (kept separate from the Windows `.venv`, so the same folder works from both Windows
and WSL). Under WSL the app opens your **Windows** browser automatically.

If Ubuntu says the `venv` module is missing:

```bash
sudo apt update && sudo apt install -y python3 python3-venv
```

### Options

```text
--port 8785       use another port
--host 0.0.0.0    listen on the network (not recommended)
--no-browser      do not open a browser window
--version         print the version and exit
```

Starting the app a second time opens the already-running instance. If another program is using the port, the app picks
the next free port and prints it in the console.

## What it scans

On first start, RulZ Model Library detects existing model folders automatically and lets you add or turn off folders in
**Settings**:

- **ComfyUI models in WSL** (for example `~/ComfyUI/models`)
- **RulZ AI Trainer outputs** (detected from your suite installation)
- **LLM Suite models folder** (for example `C:\LLM`)
- **Hugging Face cache** (`hub` folders on Windows and WSL)
- **Your own folders** on Windows or WSL

Supported extensions: `.safetensors`, `.sft`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin`, `.onnx` (small `.bin`/`.pt`/`.pth`
files under 1 MB are skipped).

## What it shows

- **Library:** sortable table of all indexed model files with filter chips (source, kind, base model, flags, and *From a
  RulZ run*), totals (files, total size, hashed count), and a detail panel showing the full path, SHA-256, every header
  metadata key, Civitai match, Hugging Face cache info, and linked RulZ AI Trainer run (job, date, trigger word).
- **Duplicates:** identical files grouped by SHA-256, biggest wasted space first, with each copy's source and path.
- **Problems:** damaged headers (`Damaged?`), same-name files with different contents (`Copies differ`), and Hugging
  Face cache hash mismatches (`Hash mismatch`).
- **Settings:** manage scanned folders, choose the WSL distro, configure automatic hashing and Civitai lookups, and
  switch between dark and light themes.

## Privacy and safety

- **Read-only on model folders:** 0.1.0 never renames, moves, edits, or deletes your model files.
- **Civitai lookups:** only the file's SHA-256 hash is sent to `civitai.com`, and only when you click **Look up on
  Civitai** or turn on automatic lookup in **Settings**. No file names, paths, or contents are ever uploaded.
- **Localhost only:** the server binds to `127.0.0.1` by default and checks the HTTP `Host` header to block DNS
  rebinding. To allow another hostname, set `RULZ_ML_ALLOWED_HOSTS=name1,name2` (`*` disables the check).

## Data folder

The index, settings, and log (`settings.json`, `index.sqlite`, `app.log`) are stored locally:

| Platform | Data folder |
| --- | --- |
| Windows | `%APPDATA%\RulZ-Model-Library` |
| WSL / Linux | `~/.config/rulz-model-library` |

Set `RULZ_ML_HOME` before starting the app to use another folder.

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`.
