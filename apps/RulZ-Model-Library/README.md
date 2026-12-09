# RulZ Model Library

A local web app that lists the AI model files on your PC across Windows and WSL, reads their headers, hashes them in
the background, finds duplicates and damaged copies, identifies files on Civitai and in the Hugging Face cache, and
links LoRAs to the RulZ AI Trainer run that produced them.

Since 0.2.0 it can also **rename, move and delete** model files. Delete never removes anything at once: files go to a
private holding folder on the same drive, where you can restore them, and are removed for good only when you empty
it or after 30 days (you choose the number in **Settings**). Old files are only removed automatically when the app could
read its settings file without a problem. Hugging Face cache files are look-only.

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
browser at <http://localhost:8785>. You need Python 3.11 or newer (<https://www.python.org/downloads/>, tick "Add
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

Starting the app a second time opens the already-running copy in your browser and does nothing else: it does not scan,
hash or remove anything. If the first copy is still starting, the second one waits up to 10 seconds for it. If another
program is using the port, the app picks the next free port and prints it in the console.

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
  many days deleted files are kept, and switch between dark and light themes. While files are looked up on Civitai, a
  line under the button shows how far it is; if the run stops (for example because Civitai asks to slow down), the line
  says why. If `settings.json` lists the same folder id twice, the second entry is ignored and the Settings tab says
  so once; the next time you change a setting the file is written without it.
- **Rebuild index** (Settings, *Index*): asks first, then makes a new, empty index **the next time you start the
  app**, and that start's scan fills it again. Every file is hashed again (the confirm window says how much data that
  is) and the Civitai details are fetched again. Until you restart nothing changes: the section says "The index will
  be rebuilt when you restart the app." and has a **Cancel the rebuild** button instead. The index you had is not
  deleted: it stays next to the new one as `index.sqlite.before-rebuild-<date>` in the data folder. Your model files
  are never touched. After the restart a note at the top of the page says the index was rebuilt, or why it could not
  be (then nothing was changed and you can ask again). The buttons are off while the settings file has a problem.

**Hash all** and the automatic hashing after a scan only cover folders that are turned on in **Settings**. If Civitai
asks the app to slow down, the lookup waits (as long as Civitai asks, at most 5 minutes; otherwise 30, 60 and 120
seconds) and tries the same file again. After three waits for one file the run stops and says so.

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
  until you empty them) are removed for good, but only when the settings file was read without a problem at that start.
  On a first start nothing is removed. If the file was damaged, missing while a backup of it exists, in use by another
  program, or had a value the app could not read, nothing is removed either, and a message at the top of the page says
  so. Damaged or incomplete entries are shown in **Holding**
  (with **Restore** and **Empty** switched off, and "Not removed automatically") and are never removed automatically.
- **Empty all** removes the entries that can be removed and leaves the others where they are. The dialog lists the
  ones it leaves, and counts only what it will really remove.
- Every action is written to `actions.log` in the data folder.

## If something goes wrong

The app shows a message at the top of the page in these cases.

- **"The settings file could not be read."** The app could not read `settings.json` or the folder list in it, or the
  file is missing while a backup of it exists. Until this is solved it changes nothing: no folders are scanned, no
  files are hashed or removed, deleted files stay in the holding folders, and the **Settings** tab is read-only. The
  page offers two buttons, depending on the case:
  - **Use the backup from <date>** puts the last good copy of the settings back (it says how many folders it lists and
    how long it keeps deleted files). It is only offered when a good backup exists.
  - **Start with default settings** starts clean: your folders are detected again, and deleted files are not removed
    automatically until you set the number of days in **Settings**.

  Both keep the file that could not be read next to it as `settings.json.broken-<date>`, and both need you to
  **restart the app** afterwards; nothing changes until then. **Start with default settings** also keeps a copy of
  the backup as it was, as `settings.json.bak.broken-<date>`, so the earlier settings are never thrown away. If the
  message says another program may be using the file, close that program (a backup, sync or editor program) and
  start the app again: nothing was changed.
- **"The library index was damaged, so a new one was made."** The index (`index.sqlite`) could not be read. The app
  kept the damaged file as `index.sqlite.broken-<date>`, made a new index and scans your folders again. Every file is
  hashed again (automatically when automatic hashing is on, otherwise with **Hash all**), and Civitai details are fetched
  again when automatic lookup is on. Your model files are not touched. You can close the message.
- **Starting the app twice.** The second start opens the running copy and exits (see Options above). If it says the
  first copy did not answer, close the first copy or wait until it has finished starting, then try again.

## Privacy and safety

- **Your files:** the app changes model files only through the actions above, after you confirm a plan. It never
  deletes anything because of a hash mismatch or a damaged header: those are only reported.
- **Civitai lookups:** only the file's SHA-256 hash is sent to `civitai.com`, and only when you click **Look up on
  Civitai** or turn on automatic lookup in **Settings**. No file names, paths, or contents are ever uploaded.
- **Localhost only:** the server binds to `127.0.0.1` by default and checks the HTTP `Host` header to block DNS
  rebinding, and refuses requests whose `Origin` names another site. To allow another hostname, set
  `RULZ_ML_ALLOWED_HOSTS=name1,name2` (`*` disables the check).

## Data folder

The index, settings, and logs are stored locally:

| Platform | Data folder |
| --- | --- |
| Windows | `%APPDATA%\RulZ-Model-Library` |
| WSL / Linux | `~/.config/rulz-model-library` |

What you can find there:

- `settings.json`: your settings and folder list.
- `settings.json.bak`: a copy of the last good settings, used by **Use the backup** above.
- `index.sqlite`: the index of your model files and their hashes.
- `app.log` and `actions.log`: what the app did, and every rename, move, delete, restore and empty. When
  `actions.log` passes 5 MB it becomes `actions.log.1` (one older file is kept) and a new one starts.
- `app.lock`: lets the app tell that it is already running. It is empty; do not delete it while the app runs.
- `settings.json.broken-<date>`, `settings.json.bak.broken-<date>` and `index.sqlite.broken-<date>`: a file the app
  set aside after a problem (the index may also have `-wal` and `-shm` files with it). `index.sqlite.before-rebuild-<date>`
  is the index you had before **Rebuild index**. They are never deleted for you; delete them yourself when you no
  longer need them.

Set `RULZ_ML_HOME` before starting the app to use another folder.

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`.
