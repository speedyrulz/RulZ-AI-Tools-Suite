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

## The new look (preview)

Since 0.12.0 there is a preview of the new look of the RulZ AI Tools Suite. Click **Try the new UI** in the top bar to
open it; **Settings**, **Appearance**, **Back to the old UI** goes back. The choice is kept for every browser tab and the
next start, and switching keeps the page you were on, your search, the Library's filters and the selected file. Scans,
hashing and file actions carry on while the page is drawn again.

![The new look: the left rail with the places, the free space on the drive and search; the Library with the selected file's panel beside the table](docs/screenshots/07-new-look.png)

- **A left rail** with five places: **Library**, **Inbox** (while the Downloads inbox is on), **Clean up** (Duplicates,
  Problems, Missing and Runs), **Space** and **Holding**. At its foot: Help, the theme and Settings. Under 1240
  pixels wide the rail shows icons only; under 700 pixels the places move to a bar at the bottom.
- **What runs now** (a scan, hashing, a re-check, a file action) shows in the rail on every page, with **Pause** and
  **Cancel**. Under it, the free space of each drive that holds a folder you scan. In a narrow window it is a ring:
  click it for the text and the buttons.
- **Search** is in the rail: **Ctrl+K** jumps to it.
- **Rescan** and **Hash all** are at the top of the Library; **Check a workflow** and **Export CSV** are in its **...**
  menu. The selected file's panel stays beside the table, and on a narrower window it slides in from the right.
- **Settings** is a page with a tile for each section. **Appearance** has the **page size**, from 75% to 110% (90% by
  default), kept for this browser only.
- Larger text and controls, and **Help** as a panel at the side.

Everything else (what is scanned, every action and setting, the data folder) is the same in both looks.

## Quick start

### With the RulZ AI Tools Suite launcher

Open *RulZ Model Library* in the launcher and click **Install**. It sets up a Python environment (`.venv`) and installs
NiceGUI. Then click **Launch**: the app starts with an icon in the notification area (system tray) and opens in your
browser. Right-click the icon and choose **Quit** to stop it. In the launcher, **Show console window** runs it in a console
window instead.

### Windows

Double-click **`start-windows.bat`**.

The first run creates a virtual environment (`.venv`) and installs the dependencies. After that the app opens in your
browser at <http://localhost:8785>. You need Python 3.11 or newer (<https://www.python.org/downloads/>, tick "Add
python.exe to PATH" during install).

On Windows the app runs with an icon in the notification area (system tray) and no console window. Right-click the icon for
**Open in browser**, **Open log** and **Quit**; Quit asks first while a file action (move, copy, rename, delete) is running; a scan or hashing is simply redone next time. The log is
`logs\model-library.log`. To run it in a console window as before (closing the window stops it), start it with
`start-windows.bat --console` (or set `RULZ_CONSOLE=1`).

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
--console         (start-windows.bat only) run in a console window instead of the tray icon
--version         print the version and exit
```

Starting the app a second time opens the already-running copy in your browser and does nothing else: it does not scan,
hash or remove anything. If the first copy is still starting, the second one waits up to 10 seconds for it. If another
program is using the port: with the tray icon the app does not start and says so ("Port N is in use by another program."
in an error box and in `logs\model-library.log`), so free the port or start it on another one; in a console window
(`--console`) it picks the next free port and prints it in the console.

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
  **Export CSV** downloads the rows the filters show (name, kind, base model, size, modified date, source, side, path,
  SHA-256, hash state, Civitai model and version, linked run, favourite, tags, note, `used_by`, the number of
  workflows that use the file (empty when no workflow folder is read), and `update_version`, the name of the newer
  Civitai version (empty when there is none or **Check Civitai for newer versions** is off).
- **Used by (workflows):** the app reads your ComfyUI workflow files (see *Workflow folders* under Settings) and the
  detail panel of a model says which workflows use it, for example *Used by 3 workflows* with their names, or *Not used
  by any workflow in your workflow folders*. Nothing shows while no workflow folder is turned on. A workflow is matched
  to a file by the model name inside it (the usual node settings, the model list ComfyUI keeps in a node, and the
  nodes inside subgraphs): a file counts when its path ends with the model folder and the name the workflow gives
  (`loras/flux/x.safetensors` for `flux/x.safetensors`; `\` in a name is read as `/`; case is ignored for Windows files
  and respected for WSL files). A file that only has the same bare name somewhere else is marked **possible**.
  **Never used** (a chip, shown only once a workflow folder has been read completely, even when it holds no workflow) lists files that no workflow names. **It
  only knows the workflow folders listed in Settings.** It cannot know about models named only in prompt text, models
  that a custom node loads by another file name, workflows kept somewhere else or on another PC, or workflows you have
  not saved, so check before you delete. Rename, Move and Delete name up to 10 of the workflows that use the file in
  their warning.
- **Check a workflow:** the **Check a workflow** button on the Library tab takes a workflow file (`.json`) or a picture
  made by ComfyUI (`.png`, up to 32 MB) and lists every model it names, with **Have** (which of your files, on which
  side, and *possible match* where only the bare name fits), **Missing**, or *Not in the same place as ComfyUI* when the
  file is only on the other side (Windows or WSL) than the ComfyUI install. For a missing model it links to the address
  stored in the workflow when that is an `https` address on `huggingface.co`, `civitai.com` or `github.com`, and
  otherwise to a Civitai and a Hugging Face search for the file name. The links only open in a new tab when you click
  them: the app sends no request itself. The file is read in memory and never saved, and nothing is changed.
- **Missing** (a tab; under **Clean up** in the new look): every model your saved workflows name that ComfyUI may not
  find, with the workflows that need it. Each one says why and offers one step: it is only on the other side (Windows
  or WSL) than ComfyUI, in **Holding** (**Restore**), in your Downloads inbox (**Open the Inbox**), in another folder
  (**Show in Library**), or not found in the scanned folders (the same links as **Check a workflow**). A banner says when
  the list may be incomplete, for example when a folder was not read or WSL did not answer. The list is read when you
  open the tab, with **Refresh**, and after a scan or a file action. `.bin`, `.pt` and `.pth` files under 1 MB are not
  listed by the app, and switched-off nodes still count, so a model can be listed that you do not need.
- **Update available:** with **Check Civitai for newer versions** on in **Settings** (off by default), the app asks
  Civitai which versions exist of the models your matched files belong to, at most once a day per model, after a
  Civitai lookup run and once a day while it is open (not in the first two minutes after the start). A file whose
  version has a newer public version gets an **Update available** chip in the Library (with its count) and, in the
  detail panel, the name and date of the newest version, **+N more** when several are newer, **Different base model**
  when the newer version is for another base model, and **Open the new version** (opens civitai.com in a new tab).
  **Check for updates now** in **Settings** starts a check at once, and a line shows how far it is and how the last
  one ended. Nothing is downloaded and no file is changed: you download the new version yourself. A file whose version
  Civitai no longer lists gets no flag. The check never runs at the same time as a Civitai lookup run.
- **Trigger words:** for a file found on Civitai the detail panel shows its type and its trigger words, each with a
  copy button, plus **Copy all**. The trigger word of a linked RulZ run has a copy button too.
- **Preview pictures:** the detail panel shows a picture of the model: a picture next to it with the same name
  (`x.preview.png`, `x.png`, ...), otherwise the sample pictures of the linked RulZ AI Trainer run. Click a picture for
  a large view. Civitai pictures are only fetched when you turn on **Download Civitai preview pictures** in
  **Settings** (off by default): then one picture per model is downloaded (at most 10 MB, only from `civitai.com`)
  into the `previews` folder of the data folder, never next to your models. Pictures Civitai marks as mature are
  blurred until you click **Show**. **Remove downloaded previews** in **Settings** deletes them all after a confirm.
  Links (shortcuts) next to a model are not followed.
- **Notes, tags and favourites:** the detail panel has a star, tags and a note for each file. They belong to the
  file's content (its SHA-256), so they follow it through renames, moves and copies; a file needs a hash before it
  can have notes. The Library has a **Favourites** filter and a tag filter, and the search also finds words in notes
  and tags. They are stored in `notes.json` in the data folder, not in the index, so **Rebuild index** keeps them.
- **Pickle warning:** `.ckpt`, `.pt`, `.pth` and `.bin` files can run code when a program loads them. The app reads
  what such a file refers to, without ever loading it, after hashing has finished. A file that refers to something
  that can run commands gets the flag **Unsafe pickle**, a red icon in the table and an entry in **Problems**; a file
  with unusual references (common for some training checkpoints) or one that could not be checked completely gets an
  amber icon. The detail panel lists what was found. Prefer a `.safetensors` version of the model where one exists.
  A warning is no proof either way: only use files from sources you trust.
- **Duplicates:** identical files grouped by SHA-256, biggest wasted space first, with each copy's source and path.
  **Keep one copy of each** (0.9.0) picks the copy that stays by a rule (the copy in a folder you choose, the oldest,
  the newest, or the shortest path) and moves the other copies to Holding in one batch (see *Batch move to Holding*).
- **Runs:** the RulZ Trainer runs that saved several model files (0.9.0), newest first, each with its files in step
  order: step or epoch, size, date, the picture next to the file and the run's sample pictures. Tick the epochs to
  keep (at least one stays ticked) and use **Move the others to Holding**. The tab only shows runs the app could link
  to the Trainer's run history, and only reads the pictures it lists.
- **Problems:** damaged headers (`Damaged?`), files whose contents changed on the disk (`Changed on disk`, see
  *Disk health re-check*), same-name files with different contents (`Copies differ`), and Hugging Face cache hash
  mismatches (`Hash mismatch`).
- **Space:** where the disk space goes: the total, then sizes (files, bytes and a bar for the share of the total) by
  source, by kind and by base model (files with no base model are under *Unknown*), the 20 biggest files (click one to
  open it in the Library), the space duplicates waste with the 10 worst groups and a link to **Duplicates**, and what
  **Empty all** would free with a link to **Holding**. Each real file is counted once: a link (symlink or junction) to
  another listed file adds nothing, and two links to one file are one file. **Hard links count as copies** (they are
  separate files to the app), so they add to the total and show up as duplicates. Only the folders that are turned on
  are counted. The tab only looks: nothing on it changes a file.
- **Disk health re-check:** finds files whose bytes changed on the disk while their size and modified date did not
  (a sign of a failing disk or memory errors). A file that has a current hash is read again **from the disk, not from
  the operating system's cache** (on Windows with unbuffered reads, in WSL with `posix_fadvise` when the agent hashes)
  and compared with its stored hash. Files are taken oldest check first, smallest first, until the run's budget
  (**Read at most N GB**, 200 by default) is used up, and the next run carries on with the rest. The read is a second
  kind of job in the hash worker: it runs only while no hash job is queued, shares **Pause** and cancel with hashing,
  and the top bar says *Re-checking*. A file that changed while it was read, or could not be read, is an error result,
  never "changed". **A re-check never changes a file**, and it never changes a stored hash: the only thing it writes is
  its own result in the index. A file found changed gets the flag **Changed on disk** (Problems, and the Library flag
  filter), and the detail panel shows both hashes and when it was last re-checked. In **Problems**, **Hash again**
  re-checks just that file (to rule out a one-off read error), and **Accept the new contents** (after a confirm) makes
  the found hash the file's hash and copies its notes, tags and favourite to the new hash when that has none; the old
  hash keeps its own, because another copy may still have the old, good contents. The app does not repair or delete the
  file: if **Duplicates** shows another copy with the old hash, that copy may be the good one. In **Settings**, *Disk
  health re-check* has **Re-check every N days** (0 = never, the default; otherwise 1 to 365), the budget (10 to
  100,000 GB), **Re-check now** and a line with the last run (date, files checked, GB read, changes found) and the
  next due date. A scheduled run starts only when an automatic rescan could (nothing else running, not in the first
  minute after start).
- **Holding:** files you deleted, and the originals of files moved to another drive, with their original path, size,
  and the date they will be removed for good. **Restore** puts them back; **Empty** and **Empty all** remove them for
  good. A line says how much space **Empty all** would free, and a search box filters the list by name or original
  path. **History** lists the last 500 file actions from `actions.log` (rename, move, delete, restore, empty,
  auto-empty), newest first, with their result.
- **Workflow folders** (Settings): the folders whose ComfyUI workflow files the app reads, kept apart from the model
  folders (they are never scanned for models). At the first start that has none, and with **Find workflow folders**,
  the app adds the `user/<name>/workflows` and `user/<name>/subgraphs` folders of the ComfyUI installs it already
  detected (nothing else is searched for). **Add a folder** takes a Windows or WSL path. Each folder has an on/off
  switch, **Rescan** and **Remove**; removing or turning off only forgets the folder and what the app read from it. The
  `.json` files (up to 10,000 per folder, links are not followed) are read again only when their size or modified time
  changed. Workflows are read at every scan of all folders (start, **Rescan all**, the automatic rescan) and by the
  folder's own **Rescan**. Workflow files are only read, never changed. Reading UI-format, API-format and picture
  workflows is built in; a file that cannot be read (damaged, not a workflow, over 32 MB) is listed as read with no
  model names.
- **Settings:** each folder has its own **Rescan** button. **Rescan automatically every N minutes** (0 = never, the
  default; otherwise 5 to 1440) rescans all folders in the background; it waits while a scan, a file action or
  hashing is running, and never runs in the first minute after start. Also: manage scanned folders, choose the WSL distro, configure automatic hashing and Civitai lookups, set how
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

## Batch move to Holding

**Keep one copy of each** (Duplicates tab) and **Move the others to Holding** (Runs tab) share one dialog. It lists
the files that will move (name, path, size, and the kept copy for duplicates), the files left as they are with the
reason, warnings (links that point at a file, workflows that use it) and the space it frees. A file that is a hard
link of its kept copy frees no space, so it is unticked; tick it to move it anyway. **Move to Holding** starts the
batch: you see how many files are done, can **Cancel** (it stops after the file in progress), and at the end the dialog
lists what was moved and what was not. Every file goes to Holding as its own entry and can be restored one at a time
from the **Holding** tab; its History tab marks them as part of a batch. If the files changed since the list was made,
the dialog says so and shows the new list. Nothing is removed for good by a batch.

## Downloads inbox

Turn it on in **Settings > Downloads inbox** by choosing the folder your browser saves models to (**Use my Downloads
folder** fills it in). The **Inbox** tab then lists the finished downloads in that folder: each one is hashed, looked
up on Civitai when the automatic lookup is on, and given a suggested ComfyUI folder. A download that is still being
written is ignored until it has been unchanged for 60 seconds. For each file you see the size, the kind or Civitai
name, the destination (a ComfyUI source and an editable subfolder), the side files that move with it, and why it is not
ticked when it is not. A file you already have shows where, with **Move to Holding** for the copy in Downloads; a
file that may not be finished shows **Maybe unfinished** and is left unticked. A file without a suggestion needs a
folder before it can be ticked. **Check now** looks at the folder at once; **Waiting for downloads to finish** lists
what is not ready yet and why. **Put models into** (Settings) picks the ComfyUI source when there is more than one.

When a saved workflow is missing a model with the same file name, the row says **Needed by** and suggests the folder
that workflow names, such as `loras/flux`. The file is left unticked, with the reason, when workflows name different
folders, when the folder does not fit the kind of model, or when nothing else tells what kind it is.

**Move ticked** shows one plan (from, to, size, side files, refusals, warnings) and moves the files only after you
confirm. You see how many are done, can **Cancel** (it stops after the file in progress), and at the end the dialog
lists what was moved and what was not. A move to another drive copies, verifies, and puts the original in Holding, so
the space in Downloads comes back when Holding is emptied. If the files changed since the plan, the dialog shows the new
plan and asks again. Nothing moves on its own.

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
  so. Damaged entries are shown in **Holding** with **Restore** and **Empty** switched off. Entries whose move into
  the holding folder did not finish keep **Restore**, which puts back the files that are there, and have **Empty**
  switched off; entries with files missing can still be emptied by hand. Neither kind is ever removed automatically
  (they say "Not removed automatically").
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
- **Workflows:** the app only reads workflow files and pictures; it never writes, moves or renames one, and the
  workflow feature sends no request. The links in **Check a workflow** are opened by your browser when you click them.
- **Civitai lookups:** only the file's SHA-256 hash is sent to `civitai.com`, and only when you click **Look up on
  Civitai** or turn on automatic lookup in **Settings**. No file names, paths, or contents are ever uploaded. With
  **Download Civitai preview pictures** on, the app also fetches the picture address Civitai gave for a match. With
  **Check Civitai for newer versions** on, the Civitai model number of files already matched is also sent (never
  names, paths or contents), at most once a day per model.
- **Downloads inbox:** the folder is only read on this PC. Nothing leaves it except the existing Civitai lookup (a
  file's SHA-256 hash), and only when automatic lookup is on. Files move only after you confirm a plan.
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

- `settings.json`: your settings, folder list and workflow folder list.
- `settings.json.bak`: a copy of the last good settings, used by **Use the backup** above.
- `index.sqlite`: the index of your model files and their hashes.
- `app.log` and `actions.log`: what the app did, and every rename, move, delete, restore and empty. When
  `actions.log` passes 5 MB it becomes `actions.log.1` (one older file is kept) and a new one starts.
- `notes.json` and `notes.json.bak`: your notes, tags and favourites, and a copy of them before the last change. If
  `notes.json` cannot be read, the app changes nothing in it, notes become read-only, and a message at the top of the
  page says so; when the backup is good, **Use the backup** puts it back and keeps the unreadable file as
  `notes.json.broken-<date>`.
- `holding-folders.json`: the holding folders in use, so files you deleted stay listed after you remove a source.
- `previews/`: Civitai pictures downloaded when **Download Civitai preview pictures** is on.
- `app.lock`: lets the app tell that it is already running. It is empty; do not delete it while the app runs.
- `settings.json.broken-<date>`, `settings.json.bak.broken-<date>` and `index.sqlite.broken-<date>`: a file the app
  set aside after a problem (the index may also have `-wal` and `-shm` files with it). `index.sqlite.before-rebuild-<date>`
  is the index you had before **Rebuild index**. They are never deleted for you; delete them yourself when you no
  longer need them.

Set `RULZ_ML_HOME` before starting the app to use another folder.

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`.

The new look's icons are from [Lucide](https://lucide.dev) 0.544.0 (ISC license): see `THIRD_PARTY_NOTICES.md`.
