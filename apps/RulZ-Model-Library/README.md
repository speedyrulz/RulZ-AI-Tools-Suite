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

- **A left rail** with five places: **Library**, **Inbox** (while the Downloads inbox is on), **Clean up** (Duplicates
  and Problems, each with a count, Missing, Runs and Backup), **Space** and **Holding**. At its foot: Help, the theme and
  Settings. Under 1240 pixels wide the rail shows icons only; under 700 pixels the places move to a bar at the bottom.
- **What runs now** (a scan, hashing, a re-check, a file action) shows in the rail on every page, with **Pause** and
  **Cancel**. Under it, the free space of each drive that holds a folder you scan (for WSL also that of the Windows
  drive holding its disk file, since 0.15.0). In a narrow window it is a ring: click it for the text and the buttons.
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

You need Python 3.11 or newer. The first run creates `.venv-linux` (kept separate from the Windows `.venv`, so the same folder works from both Windows
and WSL). Under WSL the app opens your **Windows** browser automatically.

If Ubuntu says the `venv` module is missing:

```bash
sudo apt update && sudo apt install -y python3 python3-venv
```

Ubuntu 22.04 comes with Python 3.10, which is too old. Install a newer one next to it and name it at the start, for
example `PYTHON=python3.12 ./start-linux.sh`.

### Options

```text
--port 8785       use another port
--host 0.0.0.0    listen on the network (not recommended)
--no-browser      do not open a browser window
--console         (start-windows.bat only) run in a console window instead of the tray icon
--version         print the version and exit
```

**Starting the app a second time** opens the already-running copy in your browser and does nothing else: it does not
scan, hash or remove anything. If the first copy is still starting, the second one waits up to 10 seconds for it.

**If another program is using the port:**

- **With the tray icon** the app does not start and says so ("Port N is in use by another program." in an error box and
  in `logs\model-library.log`). Free the port or start the app on another one.
- **In a console window** (`--console`) it picks the next free port and prints it in the console.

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

Backup folders (`RulZ-Model-Backup`) are never listed, and cannot be added as a folder (0.16.0).

## What it shows

Each part below starts with what it does; open **More details** for the rest.

### Library

A sortable table of all indexed model files, with filter chips, totals and a detail panel for the selected file.

Since 0.21.0 you can tick several files and favourite them, tag them or move them to Holding together.

<details>
<summary>More details</summary>

- **Tick several** (0.21.0): while something is ticked, a bar under the table shows how many files and how big they are,
  with **Favourite**, **Unfavourite**, **Add tag**, **Remove tag**, **Move to Holding**, **Select all N shown** and
  **Clear**. The box in the table's header ticks the page on screen; **Select all N shown** ticks every page. A page
  shows at most 250 files.
- Only files the filters and the search show stay ticked, so a hidden file is never changed or moved. The ticks are not
  saved.
- Tags and favourites are added on top of what each file has, and saved in one go (`notes.json.bak` is the state before).
  A file that would get more than 20 tags is left as it is and named in the message. A file needs a hash first. Identical
  copies share tags and favourites, so a copy you did not tick changes too; the message says so.
  **Unfavourite** and **Remove tag** ask first.
- **Move to Holding** shows the list of the ticked files and waits for your OK (see *Batch move to Holding*). There is no
  bulk move, rename or note editing.
- **Filter chips:** source, kind, base model, flags, and *From a RulZ run*.
- **Totals:** files, total size, hashed count.
- **Detail panel:** the full path, SHA-256, every header metadata key, Civitai match, Hugging Face cache info, and the
  linked RulZ AI Trainer run (job, date, trigger word).
- **Export CSV** downloads the rows the filters show. The columns are name, kind, base model, size, modified date,
  source, side, path, SHA-256, hash state, Civitai model and version, linked run, favourite, tags, note, and:
  - `used_by`: the number of workflows that use the file (empty when no workflow folder is read).
  - `update_version`: the name of the newer Civitai version (empty when there is none or **Check Civitai for newer
    versions** is off).

</details>

### Base model and kind

**Base model** shows one clean name, such as FLUX.1 dev, SDXL or Wan 2.2 14B. The detail panel says where it and the
kind come from, and lets you set either yourself.

<details>
<summary>More details</summary>

- **Where the name comes from**, first match wins: your own choice, Civitai, the file's `modelspec` entry, the linked
  RulZ AI Trainer run, the names and shapes of the file's layers, other header entries. If none of them is recognised,
  the file's own text is shown as it is. The detail panel also shows that text (*In the file: ...*) when it differs.
- Of the entries after Civitai, one that the layers prove wrong is passed over, and a later one can make the name more
  exact: *Wan 14B* from the layers and *Wan 2.2* in the header give *Wan 2.2 14B*.
- **It can still be wrong.** A file can carry wrong information that its layers cannot disprove. Some names
  stay general (*Wan*, *FLUX.1*), Pony, Illustrious and NoobAI look like SDXL by their layers, and GGUF files have no
  layer rules. The layer rules were proven on public models, not on yours. Set the right one by hand.
- **Setting it yourself:** pick a name or a kind from the list, or type your own base model name (at most 60
  characters) and press Enter. It is saved at once. **Automatic** goes back to what the app works out.
- **A file needs a hash first.** Your choice belongs to the file's content (its SHA-256): it survives rename, move and
  **Rebuild index**, and identical copies share it. **Accept** in **Problems** copies it to the new contents.
- The filter, search, **Space** tab and **Export CSV** use the names shown. The search still finds the file's own text.
- **Kinds** now include Style model, Model patch, Latent upscaler, Audio encoder, Hypernetwork, GLIGEN, PhotoMaker and
  IP-Adapter, from the ComfyUI folder the file is in.
- Your choices are kept in `overrides.json` in the data folder.
- **After the update**, the first scan reads the header of every safetensors and GGUF file once more, so it takes
  longer than usual. No file is hashed again.

</details>

### Used by (workflows)

The detail panel says which of your ComfyUI workflows use a model, and the **Never used** chip lists files that no
workflow names.

**It only knows the workflow folders listed in Settings, so check before you delete.** It cannot know about models named
only in prompt text, models that a custom node loads by another file name, workflows kept somewhere else or on another
PC, or workflows you have not saved.

<details>
<summary>More details</summary>

- The panel says, for example, *Used by 3 workflows* with their names, or *Not used by any workflow in your workflow
  folders*. Nothing shows while no workflow folder is turned on (see *Workflow folders* below).
- A workflow is matched to a file by the model name inside it: the usual node settings, the model list ComfyUI keeps in
  a node, and the nodes inside subgraphs.
- A file counts when its path ends with the model folder and the name the workflow gives (`loras/flux/x.safetensors`
  for `flux/x.safetensors`). `\` in a name is read as `/`. Case is ignored for Windows files and respected for WSL
  files.
- A file that only has the same bare name somewhere else is marked **possible**.
- **Never used** shows only once a workflow folder has been read completely, even when it holds no workflow.
- Rename, Move and Delete name up to 10 of the workflows that use the file in their warning.

</details>

### Check a workflow

Give this button on the Library tab a workflow file (`.json`) or a picture made by ComfyUI (`.png`, up to 32 MB), and it
lists every model the workflow names and whether you have it.

<details>
<summary>More details</summary>

- **Have:** which of your files, on which side, and *possible match* where only the bare name fits.
- **Missing:** a link to the address stored in the workflow when that is an `https` address on `huggingface.co`,
  `civitai.com` or `github.com`, and otherwise to a Civitai and a Hugging Face search for the file name.
- ***Not in the same place as ComfyUI*:** the file is only on the other side (Windows or WSL) than the ComfyUI install.

The links only open in a new tab when you click them: the app sends no request itself. The file is read in memory and
never saved, and nothing is changed.

</details>

### Missing

A tab (under **Clean up** in the new look) with every model your saved workflows name that ComfyUI may not find, and the
workflows that need it. Each one says why and offers one step.

<details>
<summary>More details</summary>

- **Only on the other side** (Windows or WSL) than ComfyUI: **Show in Library**.
- **In Holding:** **Restore**.
- **In your Downloads inbox:** **Open the Inbox**.
- **In another folder:** **Show in Library**.
- **In your backup:** **Copy back** (see *Backup*).
- **Not found** in the scanned folders: the same links as **Check a workflow**.
- A banner says when the list may be incomplete, for example when a folder was not read or WSL did not answer.
- The list is read when you open the tab, with **Refresh**, and after a scan or a file action.
- `.bin`, `.pt` and `.pth` files under 1 MB are not listed by the app, and switched-off nodes still count, so a model can
  be listed that you do not need.

</details>

### Update available

With **Check Civitai for newer versions** on in **Settings** (off by default), files whose model has a newer public
version on Civitai get an **Update available** chip. Nothing is downloaded: you download the new version yourself.

<details>
<summary>More details</summary>

- The app asks Civitai which versions exist of the models your matched files belong to, at most once a day per model:
  after a Civitai lookup run, and once a day while it is open (not in the first two minutes after the start). The check
  never runs at the same time as a Civitai lookup run.
- The chip is in the Library, with its count. The detail panel shows the name and date of the newest version, **+N
  more** when several are newer, **Different base model** when the newer version is for another base model, and **Open
  the new version** (opens civitai.com in a new tab).
- **Check for updates now** in **Settings** starts a check at once, and a line shows how far it is and how the last one
  ended.
- A file whose version Civitai no longer lists gets no flag. No file is changed.

</details>

### Trigger words, pictures and notes

- **Trigger words:** for a file found on Civitai the detail panel shows its type and its trigger words, each with a copy
  button, plus **Copy all**. The trigger word of a linked RulZ run has a copy button too.
- **Preview pictures:** a picture next to the model with the same name, otherwise the sample pictures of the linked RulZ
  AI Trainer run. Click a picture for a large view.
- **Notes, tags and favourites:** the detail panel has a star, tags and a note for each file. A file needs a hash before
  it can have them.

<details>
<summary>More details</summary>

**Preview pictures**

- A picture next to the model is one named `x.preview.png`, `x.png` and so on. Links (shortcuts) next to a model are not
  followed.
- Civitai pictures are only fetched when you turn on **Download Civitai preview pictures** in **Settings** (off by
  default): then one picture per model is downloaded (at most 10 MB, only from `civitai.com`) into the `previews` folder
  of the data folder, never next to your models.
- Pictures Civitai marks as mature are blurred until you click **Show**.
- **Remove downloaded previews** in **Settings** deletes them all after a confirm.

**Notes, tags and favourites**

- They belong to the file's content (its SHA-256), so they follow it through renames, moves and copies.
- The Library has a **Favourites** filter and a tag filter, and the search also finds words in notes and tags.
- They are stored in `notes.json` in the data folder, not in the index, so **Rebuild index** keeps them.

</details>

### Pickle warning

`.ckpt`, `.pt`, `.pth` and `.bin` files can run code when a program loads them. The app reads what such a file refers to,
without ever loading it, and flags a file that can run commands as **Unsafe pickle**.

**A warning is no proof either way: only use files from sources you trust**, and prefer a `.safetensors` version of the
model where one exists.

<details>
<summary>More details</summary>

- The check runs after hashing has finished. The detail panel lists what was found.
- **Red icon:** the file refers to something that can run commands. It gets the flag **Unsafe pickle** and an entry in
  **Problems**.
- **Amber icon:** unusual references (common for some training checkpoints), or a file that could not be checked
  completely. PyTorch's very old tar format always gets at least this one.

</details>

### Duplicates

Identical files grouped by SHA-256, biggest wasted space first, with each copy's source and path. **Keep one copy of
each** (0.9.0) picks the copy that stays by a rule (the copy in a folder you choose, the oldest, the newest, or the
shortest path) and moves the other copies to Holding in one batch (see *Batch move to Holding*).

Since 0.20.0 **Keep these on purpose** marks a group whose copies you want, so it no longer counts as waste.

<details>
<summary>More details</summary>

- A kept group has no **Duplicate** flag, is not in the duplicate figures of the Library and **Space** or in the count
  on **Duplicates**, and **Keep one copy of each** skips it. The total size still includes its files: they use the disk.
- Kept groups are listed under **Kept on purpose**, closed until you open it, with **Stop keeping**. **Delete this
  copy** works there too, and the file's panel in the Library says **Extra copies kept on purpose**.
- The mark is for the places the files are in now. A copy in any other place, new, moved or renamed (also with the app's
  own **Move** and **Rename**), brings the whole group back; mark it again if you still want it. On Windows a change of
  capital letters only is the same place.
- Deleting or restoring one of the kept copies, turning its source off and on, or a link to it does not bring the group
  back. A group you mark while a source is off does not include the copies there: it shows again with that source.
- A group cannot be marked while a file action runs.
- Keeping changes no file. The marks are in `keep-both.json` in the data folder, so **Rebuild index** keeps them.

</details>

### Runs

The RulZ Trainer runs that saved several model files (0.9.0), newest first. Tick the files to keep (at least one stays
ticked) and use **Move the others to Holding**.

Each run lists its files in step order: step or epoch, size, date, the picture next to the file and the run's sample
pictures. The tab only shows runs the app could link to the Trainer's run history, and only reads the pictures it lists.

Since 0.19.0 each file also shows the likeness score the Trainer recorded for it, and the highest of its run has the
badge **Highest likeness**.

<details>
<summary>More details</summary>

- The scores are the smoothed probe scores of the Trainer's likeness chart, the ones it picks its best file by.
  Compare them only within one run: they are not percentages, and the scale can differ from run to run.
- A file has a score only when the Trainer probed at its step. There is no nearest step and no guess, so many files have
  none, and so do the files in a `state_` folder.
- A `_best` file shows the value the Trainer wrote into it. Face-only, body-only and one person's own best files are
  labelled as such and never get the badge; neither does the held-out best, which shows the probe score at its step.
- In a race each file uses its own configuration's scores. With several people the score is the weakest person's, and
  the line says so.
- No score where the file's weights may differ from the probed ones: the LoRA saved at a timestep switch, the last save
  of a run with Keel's lookahead (every save when the lookahead follows the held-out photos or probes run on a second
  GPU), and a racer dropped by hand in a relay race. The app cannot see this for a run whose probes your PC rendered for
  a rented machine.
- For a fine-tune the score is the fine-tuned model's; the LoRAs taken from it can differ a little.
- A copy of a run's file elsewhere (same SHA-256) has the same score. Ties all get the badge.
- Nothing is ticked, unticked or moved because of a score.

</details>

### Backup

Since 0.16.0 you can keep checked copies of chosen models in a folder on another drive, and copy them back.

1. **Choose a folder.** Open **Backup** (a tab; in the new look a view of **Clean up**), type a folder on another
   drive, for example a USB drive, and press **Use this folder**. The app makes a folder called `RulZ-Model-Backup` in
   it. There is no folder picker.
2. **Back up.** Tick the files and press **Back up ticked**. Read the plan and confirm. Each file is copied, read back,
   compared with its SHA-256, flushed and seen again under its final name before it counts as **Backed up**. Your own
   files are only read.
3. **Check** reads a backup again and compares it with its SHA-256 (**Check the backups** does all of them). It writes
   nothing to the drive.
4. **Copy back** puts a copy into a folder of one of your sources: the folder it came from when a source still holds
   that place, or another one you choose, under its own or a new name. It never overwrites. Rescan afterwards to list
   the file.

<details>
<summary>More details</summary>

**What it protects against, and what not**

- It helps when a model is deleted or damaged, or the drive it is on fails, and the backup drive is still good.
- Two partitions of one physical disk look like two drives to the app. Such a backup is lost with the disk.
- WSL's own disk is a file on a Windows drive. A backup on that drive does not protect WSL files. The app refuses it
  when it can tell which drive that is.
- Nothing is scheduled. A backup is made only when you press the button, and a file that changes later is not backed
  up again by itself.
- No network drives, network paths, CD or DVD drives.
- The app never deletes or overwrites an old backup, and has no button to remove one. Delete folders in File Explorer
  yourself; the next **Check** then says **Missing** for them.
- It has not yet been tried on a real USB drive or with a real WSL disk.

**The list**

- One row per file content (SHA-256). The first view shows files you trained, favourites, files not found on Civitai
  and files that have a backup; **Show all files** shows the rest.
- Files you trained and favourites are ticked when they have no good backup.
- A file needs a current hash first. Files that are only in a Hugging Face cache, damaged files, links without a model
  file name and Downloads inbox files are not backed up.
- Status: **Not backed up**, **Backed up**, **Not confirmed**, **Not checked**, **Missing**, **Changed**, **Could not be
  read**.

**Backing up**

- The side files (previews, notes) go with the model, except when two models share them.
- Refused, each with its reason: a file on the same drive as the backup folder, a file of 4 GB or more on FAT32, a date
  outside 1980 to 2107 on FAT or exFAT, and no room left (the files plus 1 GiB).
- **Cancel** stops the copy, also in the middle of a file; finished backups stay. Rescans and other file actions are
  off until it ends.
- A backup that changed on the drive is left as it is: backing up again makes a new copy next to it.
- **Not confirmed** means the copy was read back but the last steps did not finish. **Check** does not change that:
  back the file up again, and the copy is read and recorded.
- Use **Safely remove** in Windows before you unplug the drive. While it is unplugged, the list keeps the last results.
- A note "could not be read back directly" means the drive did not allow reading past the cache. Unplug it, plug it in
  and run **Check**. On a drive that never allows it, the note stays.
- Unfinished copies on the drive are listed, never deleted by the app.

**Missing view:** when a workflow needs a file that is not found and you have a backup with that name, it says **In your
backup** and offers **Copy back**.

**Turn off** only forgets the folder. Nothing on the drive is deleted.

**Copy back into WSL:** WSL must see the drive. If it does not, run `wsl --shutdown` with the drive plugged in and try
again, or copy back to a Windows folder.

</details>

### Problems

| Flag | Meaning |
| --- | --- |
| `Damaged?` | The file's header is damaged |
| `Changed on disk` | The contents changed on the disk (see *Disk health re-check*) |
| `Copies differ` | Files with the same name have different contents |
| `Hash mismatch` | A Hugging Face cache file does not match its hash |
| `Unsafe pickle` | The file refers to something that can run commands (see *Pickle warning*) |

### Space

Where the disk space goes: the total, then by source, by kind and by base model, the 20 biggest files, the space
duplicates waste, and what **Empty all** would free. The tab only looks: nothing on it changes a file. **Hard links count as copies.**

With WSL folders, a **WSL disk** card (0.15.0) shows how much room the Windows drive under WSL really has.

<details>
<summary>More details</summary>

- **WSL disk:** WSL keeps its files in one disk file (`ext4.vhdx`) on a Windows drive, and can report far more free
  space than that drive has. The card shows the size of the disk file, the space used inside WSL, the free space on the
  Windows drive, and about how much Windows still holds for files deleted inside WSL (an estimate). It says **Low
  space** under 10% free.
- Deleting files or emptying Holding inside WSL does not make the disk file smaller. The app never shrinks it, never
  stops WSL and runs no `wsl` command for this.
- A move from Windows into WSL warns when the Windows drive has less free than the files plus 1 GiB. It does not
  refuse, because WSL can reuse space already inside the disk file.
- The card is shown only on Windows, for a WSL 2 distro with a turned-on folder on its own disk (not under `/mnt/`).

- Sizes show files, bytes and a bar for the share of the total. Files with no base model are under *Unknown*.
- The duplicate figures leave out the groups you keep on purpose (0.20.0); the total does not.
- Click one of the biggest files to open it in the Library. The 10 worst duplicate groups have a link to
  **Duplicates**, and **Empty all** has one to **Holding**.
- Each real file is counted once: a link (symlink or junction) to another listed file adds nothing, and two links to
  one file are one file.
- Hard links are separate files to the app, so they add to the total and show up as duplicates.
- Only the folders that are turned on are counted.

</details>

### Disk health re-check

Finds files whose bytes changed on the disk while their size and modified date did not: a sign of a failing disk or
memory errors. **A re-check never changes a file**. The app changes it only when you start a repair (see *Repair from a
healthy copy* below).

<details>
<summary>More details</summary>

**How it reads**

- A file that has a current hash is read again **from the disk, not from the operating system's cache** (on Windows with
  unbuffered reads, in WSL with `posix_fadvise` when the agent hashes) and compared with its stored hash.
- Files are taken oldest check first, smallest first, until the run's budget (**Read at most N GB**, 200 by default) is
  used up. The next run carries on with the rest.
- It runs only while no hash job is queued, shares **Pause** and cancel with hashing, and the top bar says
  *Re-checking*.
- A file that changed while it was read, or could not be read, is an error result, never "changed".
- It never changes a stored hash: the only thing it writes is its own result in the index.

**When a file changed**

- It gets the flag **Changed on disk** (Problems, and the Library flag filter). The detail panel shows both hashes and
  when it was last re-checked.
- **Hash again** in **Problems** re-checks just that file, to rule out a one-off read error.
- **Accept the new contents** (after a confirm) makes the found hash the file's hash and copies its notes, tags and
  favourite to the new hash when that has none. The old hash keeps its own, because another copy may still have the
  old, good contents.
- **Repair from a healthy copy** replaces the file with a checked good copy (see below).

**In Settings**

- **Re-check every N days** (0 = never, the default; otherwise 1 to 365), the budget (10 to 100,000 GB) and **Re-check
  now**.
- A line shows the last run (date, files checked, GB read, changes found) and the next due date.
- A scheduled run starts only when an automatic rescan could: nothing else running, and not in the first minute after
  start.

</details>

### Repair from a healthy copy

Since 0.17.0 a file flagged **Changed on disk** can be replaced by a checked healthy copy: press **Repair from a healthy
copy** in **Problems**. The damaged file is kept in **Holding**. **Not tested on real Windows or WSL drives by the
author.**

<details>
<summary>More details</summary>

**You need a healthy copy.** It is one of these:

- Another file in your library with the SHA-256 the damaged file should have, and no problem flag (**Unsafe pickle** is
  only a warning). A Hugging Face cache file can be used. A link or a hard link of the damaged file cannot.
- Your backup of that content, when the backup drive is connected.

**A Windows file whose only healthy copy is on WSL's own disk** is not repaired straight from there. Back up that copy
first (**Backup**), then repair from the backup.

**What happens**

1. The damaged file is read once more. If it reads correctly now, nothing is changed. If it reads differently from the
   last re-check, the repair is refused: that points to trouble with the memory or the drive.
2. The healthy copy is copied next to the damaged file, read back and compared with the SHA-256. Until here the damaged
   file is not touched, and you can cancel.
3. The damaged file goes to **Holding** and the good copy gets its name. Nothing is overwritten. The healthy copy and
   the backup drive are only read.

**The damaged file** waits in **Holding**, in the holding folder of its drive. It is never removed automatically, and
**Empty all** leaves it out. It stays until you press **Empty** on that entry. Do that once the repaired file works.

**If ComfyUI has this model loaded, restart it.** It may go on using the damaged contents until then.

**After a crash, a power cut or a lost answer from WSL** the app keeps a note of the open repair (`repairs.json`). At
the next start it looks at it before anything is scanned. It finishes the repair, undoes it, or leaves the files alone
and says what is where. A message on the page has the result. While something is still open, a message at the top of the
page stays, with two buttons:

- **Try again** looks once more, for example after you connect the drive or start WSL.
- **Stop tracking** gives the repair up. The app reads the file first, which takes a while for a large one:
  - It is the good copy: the flag is cleared.
  - It still has the damaged contents: the flag stays, and you can repair it again.
  - It is another file, is not there or cannot be read: the app says so. It drops the old SHA-256 and re-check result, so
    the file is hashed as it is.

  The message names the places and the SHA-256 the file should have. A damaged file in Holding stays there. The good
  copy next to it is kept when nothing has the name of the file: rename it to that name to use it.

While a repair is open, the app does nothing else with that file: no rename, move, delete, re-check or **Accept**. Its
source cannot be turned off or removed, and the index cannot be rebuilt.

**Limits**

- Only for **Changed on disk**. Other flags have no trusted SHA-256.
- Not for Hugging Face cache files (they are look-only) or for links (repair the file the link points to).
- The file's drive needs free space for the file plus 1 GiB.
- A file with several hard links is repaired under this name only. The other names keep the damaged contents.
- On Windows, a file that another program has open is not repaired: close that program and try again.
- If the app is stopped before it has noted the repair, the damaged file is untouched, but an unfinished copy
  (`<name>.rulz-repair.rulz-partial-...`) may stay next to it.
- **Not tested on real Windows or WSL drives by the author.** It was built and tested on Linux. It was not tried with a
  model that ComfyUI has open, or with a real power cut.

</details>

### Holding

Files you deleted, and the originals of files moved to another drive, with their original path, size, and the date they
will be removed for good. **Restore** puts them back; **Empty** and **Empty all** remove them for good. The damaged file
of a repair is also kept here: it has no removal date, and only **Empty** on that entry removes it.

A line says how much space **Empty all** would free, and a search box filters the list by name or original path.
**History** lists the last 500 file actions from `actions.log` (rename, move, delete, restore, empty, auto-empty), newest
first, with their result. If a holding folder cannot be read (for example because WSL does not answer), the tab says so:
files held there are not lost, only not shown.

### Workflow folders (Settings)

The folders whose ComfyUI workflow files the app reads, kept apart from the model folders (they are never scanned for
models). Workflow files are only read, never changed.

<details>
<summary>More details</summary>

- At the first start that has none, and with **Find workflow folders**, the app adds the `user/<name>/workflows` and
  `user/<name>/subgraphs` folders of the ComfyUI installs it already detected (nothing else is searched for).
- **Add a folder** takes a Windows or WSL path. Each folder has an on/off switch, **Rescan** and **Remove**; removing or
  turning off only forgets the folder and what the app read from it.
- The `.json` files (up to 10,000 per folder, links are not followed) are read again only when their size or modified
  time changed.
- Workflows are read at every scan of all folders (start, **Rescan** at the top of the page, the automatic rescan) and by
  the folder's own **Rescan**.
- Reading UI-format, API-format and picture workflows is built in. A file that cannot be read (damaged, not a workflow,
  over 32 MB) is listed as read with no model names.

</details>

### Settings

Manage the scanned folders, choose the WSL distro, configure automatic hashing and Civitai lookups, set how many days
deleted files are kept, and switch between dark and light themes.

<details>
<summary>More details</summary>

- Each folder has its own **Rescan** button.
- **Rescan automatically every N minutes** (0 = never, the default; otherwise 5 to 1440) rescans all folders in the
  background. It waits while a scan, a file action or hashing is running, and never runs in the first minute after
  start.
- **Hash all** and the automatic hashing after a scan only cover folders that are turned on.
- While files are looked up on Civitai, a line under the button shows how far it is. If the run stops, the line says why.
- If Civitai asks the app to slow down, the lookup waits (as long as Civitai asks, at most 5 minutes; otherwise 30, 60
  and 120 seconds) and tries the same file again. After three waits for one file the run stops and says so.
- If `settings.json` lists the same folder id twice, the second entry is ignored and the Settings tab says so once. The
  next time you change a setting the file is written without it.

</details>

### Rebuild index (Settings, *Index*)

Makes a new, empty index **the next time you start the app**, and that start's scan fills it again. It asks first. Your
model files are never touched.

<details>
<summary>More details</summary>

- Every file is hashed again (the confirm window says how much data that is) and the Civitai details are fetched again.
- Until you restart nothing changes: the section says "The index will be rebuilt when you restart the app." and has a
  **Cancel the rebuild** button instead.
- The index you had is not deleted: it stays next to the new one as `index.sqlite.before-rebuild-<date>` in the data
  folder.
- After the restart a note at the top of the page says the index was rebuilt, or why it could not be (then nothing was
  changed and you can ask again).
- The buttons are off while the settings file has a problem.

</details>

## Batch move to Holding

**Keep one copy of each** (Duplicates tab), **Move the others to Holding** (Runs tab) and, since 0.21.0, **Move to
Holding** for the ticked files of the Library share one dialog. It shows what will move and waits for your OK. Nothing
is removed for good by a batch.

<details>
<summary>More details</summary>

- **The list** has the files that will move (name, path, size, and the kept copy for duplicates), the files left as they
  are with the reason, warnings (links that point at a file, workflows that use it) and the space it frees.
- **Last copy** (0.21.0): a file of which no healthy copy would be left says so, and the top of the dialog says how many
  there are. A copy counts only when it is another file (not a link to it or another path of it), stays where it is, is
  in a source that is turned on, has a current hash and no problem, and is on disk as the last scan saw it.

  A file without a current hash says that the app cannot tell. It is a warning: you can still move the files.
- **Hard links:** a file that is a hard link of its kept copy frees no space, so it is unticked; tick it to move it
  anyway.
- **Keep one copy of each** skips the groups you keep on purpose (0.20.0) and says so.
- **Move to Holding** starts the batch. You see how many files are done and can **Cancel** (it stops after the file in
  progress). At the end the dialog lists what was moved and what was not.
- **Every file is its own entry** in **Holding** and can be restored one at a time. The History marks them as part of a
  batch.
- If the files changed since the list was made, the dialog says so and shows the new list.

</details>

**Not checked:** when the app cannot confirm the kept copy after a move (for example because WSL stopped answering), the
batch stops and the moved file stays in Holding marked **Not checked**. It is never removed by the auto-empty or **Empty
all**. Check the kept copy, then restore or empty it by hand.

## Downloads inbox

Turn it on in **Settings > Downloads inbox** by choosing the folder your browser saves models to (**Use my Downloads
folder** fills it in). The **Inbox** tab then lists the finished downloads, suggests a ComfyUI folder for each, and moves
the ones you tick. Nothing moves on its own.

**It needs a ComfyUI folder the app found itself** (`~/ComfyUI/models` in WSL). A folder you add by hand, such as a
ComfyUI install on Windows, is scanned but cannot be the destination.

<details>
<summary>More details</summary>

**The list**

- Each file is hashed, looked up on Civitai when the automatic lookup is on, and given a suggested ComfyUI folder.
- A download that is still being written is ignored until it has been unchanged for 60 seconds. **Waiting for downloads
  to finish** lists what is not ready yet and why. **Check now** looks at the folder at once.
- For each file you see the size, the kind or Civitai name, the destination (a ComfyUI source and an editable subfolder),
  the side files that move with it, and why it is not ticked when it is not.
- A file you already have shows where, with **Move to Holding** for the copy in Downloads.
- A file that may not be finished shows **Maybe unfinished** and is left unticked. That is also every `.onnx` file and
  every PyTorch file in the old format, because nothing in them shows that the whole file is there.
- A file without a suggestion needs a folder before it can be ticked.
- When a saved workflow is missing a model with the same file name, the row says **Needed by** and suggests the folder
  that workflow names, such as `loras/flux`. The file is left unticked, with the reason, when workflows name different
  folders, when the folder does not fit the kind of model, or when nothing else tells what kind it is.
- **Put models into** (Settings) picks the ComfyUI source when there is more than one.

**Move ticked**

- It shows one plan (from, to, size, side files, refusals, warnings) and moves the files only after you confirm.
- You see how many are done and can **Cancel** (it stops after the file in progress). At the end the dialog lists what
  was moved and what was not.
- A move to another drive copies, verifies, and puts the original in Holding, so the space in Downloads comes back when
  Holding is emptied.
- A move into WSL adds one warning when the Windows drive holding WSL's disk file has too little free space for the
  whole list (see *Space*).
- If the files changed since the plan, the dialog shows the new plan and asks again.

</details>

## File actions

Select a file in **Library** and use **Rename**, **Move** or **Delete**; the **Duplicates** tab also has **Delete this
copy** on each copy (never on the last one). Every action first shows a plan: every file it touches with its size,
where it goes, warnings, or why it is refused. Nothing happens until you confirm, and if the files changed since you
looked, the app shows the new plan and asks again.

- **Never overwrites:** an action is refused as a whole when any target name already exists, on Windows and in WSL.
- **Delete** moves the files to a holding folder on the same drive. It frees no space until the entry is emptied or
  reaches its age limit.
- **Auto-empty:** at each start, held entries older than the number of days in **Settings** (default 30; 0 = keep until
  you empty them) are removed for good. The damaged file of a repair is never removed this way.

<details>
<summary>More about rename and move</summary>

- **Side files travel with the model:** a preview image, `.json`, `.yaml`, `.txt`, `.civitai.info` and similar files with
  the model's name are renamed, moved, held and restored together with it. When two models share a name (for example
  `x.safetensors` and `x.gguf`), their side files stay where they are.
- **Rename** keeps the file's extension, so the file stays in the library. ComfyUI workflows that use the old name need
  the new one.
- **Move within one drive** is a plain move.
- **Move to another drive, or between Windows and WSL**, copies the files, reads the copy back and checks it against an
  independent SHA-256 of the original (the file is hashed first if it has no current hash). Only then does the original
  go to the holding folder.
- If the copy does not match, the copy is removed and the original is kept: this can mean disk or memory damage, and
  **Hash the original again** lets you retry.
- A move can be cancelled; the half-made copy is removed.

</details>

<details>
<summary>More about delete, the holding folder and auto-empty</summary>

**Where the files go**

- `<drive>:\.rulz-model-trash` on Windows, `~/.rulz-model-trash` in WSL. When a folder is a link or junction to another
  local drive, the holding folder of that drive is used.
- Holding folders are private to your user account. Drives without file permissions (FAT/exFAT) and network paths cannot
  hold files, so delete is not offered there.

**When auto-empty removes nothing**

- The settings file must have been read without a problem at that start. On a first start nothing is removed.
- If the file was damaged, missing while a backup of it exists, in use by another program, or had a value the app could
  not read, nothing is removed either, and a message at the top of the page says so.

**Entries with a problem** are never removed automatically (they say "Not removed automatically"):

| Entry | **Restore** | **Empty** |
| --- | --- | --- |
| Damaged | Off | Off |
| Its move into the holding folder did not finish | Puts back the files that are there | Off |
| The same, with none of its files in the holding folder | Nothing to put back | Takes the entry off the list |
| Files missing | Puts back the files that are there | By hand |

**Empty all** removes the entries that can be removed and leaves the others where they are. The dialog lists the ones it
leaves, and counts only what it will really remove.

</details>

Every action is written to `actions.log` in the data folder.

## If something goes wrong

The app tells you in these cases, mostly with a message at the top of the page.

- **"The settings file could not be read."** Until this is solved the app changes nothing: no folders are scanned, no
  files are hashed or removed, deleted files stay in the holding folders, and the **Settings** tab is read-only. Use one
  of the two buttons, then **restart the app**:
  - **Use the backup from \<date\>** puts the last good copy of the settings back (it says how many folders it lists and
    how long it keeps deleted files). It is only offered when a good backup exists.
  - **Start with default settings** starts clean: your folders are detected again, and deleted files are not removed
    automatically until you set the number of days in **Settings**.

  If the message says another program may be using the file, close that program (a backup, sync or editor program) and
  start the app again: nothing was changed.

  <details>
  <summary>When it happens and what is kept</summary>

  - The app could not read `settings.json` or the folder list in it, or the file is missing while a backup of it exists.
  - Both buttons keep the file that could not be read next to it as `settings.json.broken-<date>`. Nothing changes until
    you restart.
  - **Start with default settings** also keeps a copy of the backup as it was, as `settings.json.bak.broken-<date>`, so
    the earlier settings are never thrown away.

  </details>
- **"These settings could not be read"** names one or more settings. The app uses the default for each of them, and old
  deleted files are not removed automatically until you change any setting and start the app again. If one of them was the
  number of days, deleted files are kept until you confirm a number.
- **"The library index was damaged, so a new one was made."** The index (`index.sqlite`) could not be read. The app
  kept the damaged file as `index.sqlite.broken-<date>`, made a new index and scans your folders again. Every file is
  hashed again (automatically when automatic hashing is on, otherwise with **Hash all**), and Civitai details are fetched
  again when automatic lookup is on. Your model files are not touched. You can close the message.
- **Starting the app twice.** The second start opens the running copy and exits (see Options above). If it says the
  first copy did not answer, close the first copy or wait until it has finished starting, then try again.
- **"The app cannot listen on the address ..."** The address in the settings (`host`) or after `--host` is not one of this
  PC. Correct it, or start with `--host 127.0.0.1`.
- **The start window says Python 3.11 or newer is needed.** Install it and start again: the app makes its environment
  (`.venv` or `.venv-linux`) again by itself when the old one cannot be used.

## Privacy and safety

- **Your files:** the app changes model files only through the actions above, after you confirm a plan. It never
  deletes anything because of a hash mismatch or a damaged header. A repair replaces a file only after you confirm it, and
  keeps the damaged one. A repair that was cut off is finished, undone or reported at the next start.
- **Backup:** your files are only read. Nothing on the backup drive is overwritten, and old backups are not deleted.
  Nothing is sent over the network.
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

<details>
<summary>The files, one by one</summary>

- `settings.json`: your settings, folder list and workflow folder list.
- `settings.json.bak`: a copy of the last good settings, used by **Use the backup** above.
- `index.sqlite`: the index of your model files and their hashes.
- `app.log` and `actions.log`: what the app did, and every rename, move, delete, restore and empty. When
  `actions.log` passes 5 MB it becomes `actions.log.1` (one older file is kept) and a new one starts.
- `notes.json` and `notes.json.bak`: your notes, tags and favourites, and a copy of them before the last change. If
  `notes.json` cannot be read, the app changes nothing in it, notes become read-only, and a message at the top of the
  page says so; when the backup is good, **Use the backup** puts it back and keeps the unreadable file as
  `notes.json.broken-<date>`.
- `overrides.json` and `overrides.json.bak`: the base models and kinds you set, and a copy of them before the last
  change. If `overrides.json` cannot be read, the app changes nothing in it and a message at the top of the page says
  so; when the backup is good, **Use the backup** puts it back and keeps the unreadable file as
  `overrides.json.broken-<date>`.
- `keep-both.json` and `keep-both.json.bak`: the duplicate groups you keep on purpose, and a copy of them before the last
  change. If `keep-both.json` cannot be read, the app changes nothing in it, no group counts as kept, and a message at
  the top of the page says so; when the backup is good, **Use the backup** puts it back and keeps the unreadable file as
  `keep-both.json.broken-<date>`.
- `backups.json` and `backups.json.bak`: what is in your backup folder and the last result for each backup, and the
  version before the last change.
- `repairs.json` and `repairs.json.bak`: the repairs that are not finished. If this file cannot be read, the app leaves
  it as it is, starts no repair and says so at the top of the page.
- `holding-folders.json`: the holding folders in use, so files you deleted stay listed after you remove a source.
- `previews/`: Civitai pictures downloaded when **Download Civitai preview pictures** is on.
- `app.lock`: lets the app tell that it is already running. It is empty; do not delete it while the app runs.
- `settings.json.broken-<date>`, `settings.json.bak.broken-<date>` and `index.sqlite.broken-<date>`: a file the app
  set aside after a problem (the index may also have `-wal` and `-shm` files with it). `index.sqlite.before-rebuild-<date>`
  is the index you had before **Rebuild index**. They are never deleted for you; delete them yourself when you no
  longer need them.

</details>

Set `RULZ_ML_HOME` before starting the app to use another folder.

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`.

The new look's icons are from [Lucide](https://lucide.dev) 0.544.0 (ISC license): see `THIRD_PARTY_NOTICES.md`.
