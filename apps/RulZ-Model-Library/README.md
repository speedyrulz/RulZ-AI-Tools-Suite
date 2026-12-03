# RulZ Model Library

A local web app that lists the AI model files on your PC across Windows and WSL, reads their headers, hashes them in
the background, finds duplicates and damaged copies, identifies files on Civitai and in the Hugging Face cache, and
links LoRAs to the RulZ AI Trainer run that produced them.

Since 0.2.0 it can also **rename, move and delete** model files. Delete never removes anything at once: files go to a
private holding folder on the same drive, where you can restore them, and are removed for good only when you empty
it or after 30 days (you choose the number in **Settings**). Hugging Face cache files are look-only.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install it is
through the suite's launcher. Guide: [the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Library).

![The library: every model file with its kind, base model, hash state and training run, and Rename, Move and Delete for the selected file](docs/screenshots/01-library.png)

| Move | Holding | Duplicates |
| --- | --- | --- |
| ![Move a file to another source](docs/screenshots/06-move.png) | ![Holding: deleted files wait here until restored or emptied](docs/screenshots/05-holding.png) | ![Duplicates](docs/screenshots/02-duplicates.png) |

| Problems | Settings |
| --- | --- |
| ![Problems](docs/screenshots/03-problems.png) | ![Settings](docs/screenshots/04-settings.png) |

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
- **Holding:** files you deleted, and the originals of files moved to another drive, with their original path, size,
  and the date they will be removed for good. **Restore** puts them back; **Empty** and **Empty all** remove them for
  good.
- **Settings:** manage scanned folders, choose the WSL distro, configure automatic hashing and Civitai lookups, set how
  many days deleted files are kept, and switch between dark and light themes.

## File actions

Select a file in **Library** and use **Rename**, **Move** or **Delete**; the **Duplicates** tab also has **Delete this
copy** on each copy (never on the last one). Every action first shows a plan: every file it touches with its size,
where it goes, warnings, or why it is refused. Nothing happens until you confirm, and if the files changed since you
looked, the app shows the new plan and asks again.

- **Side files travel with the model:** a preview image, `.json`, `.yaml`, `.txt`, `.civitai.info` and similar files
  with the model's name are renamed, moved, held and restored together with it. When two models share a name (for
  example `x.safetensors` and `x.gguf`), their side files stay where they are.
- **Never overwrites:** an action is refused as a whole when any target name already exists, on Windows and in WSL.
- **Rename** keeps the file's extension, so the file stays in the library. ComfyUI workflows that use the old name
  need the new one.
- **Move within one drive** is a plain move. **Move to another drive, or between Windows and WSL**, copies the files,
  reads the copy back and checks it against an independent SHA-256 of the original (the file is hashed first if it has
  no current hash). Only then does the original go to the holding folder. If the copy does not match, the copy is
  removed and the original is kept: this can mean disk or memory damage, and **Hash the original again** lets you
  retry. A move can be cancelled; the half-made copy is removed.
- **Delete** moves the files to the holding folder on the same drive: `<drive>:\.rulz-model-trash` on Windows,
  `~/.rulz-model-trash` in WSL. It frees no space until the entry is emptied or reaches its age limit. Holding
  folders are private to your user account; drives without file permissions (FAT/exFAT) and network paths cannot hold
  files, so delete is not offered there.
- **Auto-empty:** at each start, held entries older than the number of days in **Settings** (default 30; 0 = keep
  until you empty them) are removed for good. Damaged or incomplete entries are shown in **Holding** and never
  removed automatically.
- Every action is written to `actions.log` in the data folder.

## Privacy and safety

- **Your files:** the app changes model files only through the actions above, after you confirm a plan. It never
  deletes anything because of a hash mismatch or a damaged header: those are only reported.
- **Civitai lookups:** only the file's SHA-256 hash is sent to `civitai.com`, and only when you click **Look up on
  Civitai** or turn on automatic lookup in **Settings**. No file names, paths, or contents are ever uploaded.
- **Localhost only:** the server binds to `127.0.0.1` by default and checks the HTTP `Host` header to block DNS
  rebinding, and refuses requests whose `Origin` names another site. To allow another hostname, set
  `RULZ_ML_ALLOWED_HOSTS=name1,name2` (`*` disables the check).

## Data folder

The index, settings, and logs (`settings.json`, `index.sqlite`, `app.log`, `actions.log`) are stored locally:

| Platform | Data folder |
| --- | --- |
| Windows | `%APPDATA%\RulZ-Model-Library` |
| WSL / Linux | `~/.config/rulz-model-library` |

Set `RULZ_ML_HOME` before starting the app to use another folder.

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`.
