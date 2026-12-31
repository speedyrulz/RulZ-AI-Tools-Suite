# RulZ Model Library

Every AI model file on your PC in one table: checkpoints, LoRAs, VAEs, text encoders and GGUF language models, from
your ComfyUI models folder in WSL, RulZ AI Trainer outputs, the LLM Suite models folder, the Hugging Face cache and
any folder you add. It reads the training details stored in each file, finds duplicates and damaged copies, names
files from Civitai and the Hugging Face cache, and links each LoRA to the RulZ AI Trainer run that made it.

Since 0.2.0 it can also **rename, move and delete** model files. Delete never removes anything at once: files go to
a private holding folder on the same drive, where you can restore them, and are removed for good only when you empty
it or after 30 days. Old files are only removed automatically when the app could read its settings file without a
problem. Hugging Face cache files are look-only.

![The library](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/model-library/screenshots/01-library.png)

## Getting started

1. Install it from the launcher, under **Models**.
2. Click **Launch**. The app starts with an icon in the system tray (notification area) and opens in your browser at
   `http://localhost:8785`. Right-click the icon for **Open in browser**, **Open log** and **Quit**; **Quit** asks first while a file
   action (move, copy, rename or delete) is running. The log is `logs\model-library.log`. To run it in a console window as
   before, turn on **Show console window** in the launcher or start it with `start-windows.bat --console`.
3. On the first start it finds your model folders by itself and scans them. Each later start rescans; only new or
   changed files are read again.

Needs Python 3.11 or newer, and no GPU. For folders inside WSL the distro needs `python3` (Ubuntu has it).

Outside the launcher, double-click `start-windows.bat` (Windows) or run `./start-linux.sh` (WSL / Ubuntu; it opens
your Windows browser). Options: `--port` (another port), `--host`, `--no-browser` and `--version`. Starting the app a
second time opens the copy that is already running and does nothing else: it does not scan, hash or remove anything.
If another program holds the port, the app started from the tray icon does not start and an error box names the port; with `--console` it takes the next free one and prints it in the console.

## Folders it scans

Your ComfyUI models folder in WSL, RulZ AI Trainer's outputs, the LLM Suite models folder, the Hugging Face cache and any folder you add.

It lists `.safetensors`, `.sft`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.bin` and `.onnx` files. Small `.bin`, `.pt` and
`.pth` files (under 1 MB) are skipped: they are configs and optimizer bits, not models.

<details>
<summary>More details</summary>

Backup folders (`RulZ-Model-Backup`) are never listed, and cannot be added as a folder (since 0.16.0).

Found by themselves (see **Settings > Folders to scan**):

| Folder | Where it is found |
| --- | --- |
| ComfyUI models (WSL) | `~/ComfyUI/models` in the distro that holds ComfyUI |
| Hugging Face cache | `~/.cache/huggingface/hub` in WSL and on Windows (or `HF_HOME` / `HF_HUB_CACHE`) |
| RulZ AI Trainer outputs | the `output` folder of the Trainer the launcher installed |
| LLM Suite models | the models folder set in RulZ LLM Suite (`C:\LLM` by default) |

**Detect folders** looks for the default folders again and adds any new ones. **Add folder** adds any other folder: pick
**Windows** or **WSL** as the side, give the path (for a WSL folder a path like `/home/you/models`) and an optional
label. A folder inside one already in the list, or one that contains it, is refused.

Switching a folder off or removing it only changes the app's list; files on disk are never touched. **Remove** asks
first: the folder's file hashes are forgotten, so adding it again means hashing its files again.

Folders inside WSL are read by a small helper that runs inside the distro with its own `python3`. That is much
faster than reading them from Windows through `\\wsl.localhost`: about 1 TB of model files is scanned in under a
minute.

</details>

## The Library tab

- **Filter chips** by source folder and kind (LoRA, checkpoint, diffusion model, VAE, text encoder, CLIP vision,
  ControlNet, upscaler, LLM, embedding, other, and since 0.18.0 the kinds listed under *Base model and kind*), a
  **base model** dropdown, and flags (**Damaged?**, **Copies
  differ**, **Hash mismatch**, **Duplicate**), plus **From a RulZ run** for LoRAs linked to a training run and
  **Clear filters**. The search box at the top matches names, base models and paths.
- **The table** lists name, kind, base model, size, source, hash state, run and flags, and sorts on any column.
- **The detail panel** for the selected file shows its path, SHA-256, every training key stored in the file (the
  kohya `ss_*` keys and others), the Civitai match, the Hugging Face repo and the training run with its trigger word.
  It has **Open folder**, **Copy path**, **Hash file** (hash just this one now, shown while it is not hashed) and the **Rename**, **Move** and
  **Delete** buttons.
- **The top bar** has **Rescan** (read the folders again; only new or changed files are read), **Hash all** (it
  becomes **Pause** while hashing), a dark/light theme switch and **Settings**.
- **Export CSV** (since 0.3.0) downloads the rows the filters show, with favourite, tags and note.

### Tick several files (since 0.21.0)

Tick files in the table and favourite them, tag them or move them to Holding together.

<details>
<summary>More details</summary>

- While something is ticked, a bar under the table shows how many files and how big they are, with **Favourite**,
  **Unfavourite**, **Add tag**, **Remove tag**, **Move to Holding**, **Select all N shown** and **Clear**. The box in the
  table's header ticks the page on screen; **Select all N shown** ticks every page. A page shows at
  most 250 files.
- Only files the filters and the search show stay ticked, so a hidden file is never changed or moved. The ticks are not
  saved.
- Tags and favourites are added on top of what each file has. A file that would get more than 20 tags is left as it is
  and named in the message. A file needs a hash first. Identical copies share tags and favourites, so a copy you did not
  tick changes too; the message says so. **Unfavourite** and **Remove tag** ask first.
- **Move to Holding** shows the list of the ticked files and waits for your OK. A file of which no healthy copy would be
  left says so, and the top of the list says how many there are. A link to the file, another path of it, a damaged or
  changed copy, and a copy in a turned-off source do not count. It is a warning: you can still move the files.
- There is no bulk move, rename or note editing.

</details>

### Base model and kind (since 0.18.0)

**Base model** shows one clean name, such as FLUX.1 dev, SDXL or Wan 2.2 14B, instead of file names, repository ids
and other header text. Under **Base model and kind** the detail panel says where each value comes from, and lets you
set either yourself.

- **Base model:** pick a name, or type your own (at most 60 characters) and press Enter. **Automatic** goes back to
  what the app works out.
- **Kind:** pick from the list. **Automatic** is the kind from the folder or the file's header.
- A file needs a hash first. Your choice belongs to the file's content, so it survives rename, move and **Rebuild
  index**, and identical copies share it.
- The filter, search, **Space** tab and **Export CSV** use the names shown.

<details>
<summary>Where the name comes from, and its limits</summary>

- First match wins: your choice, Civitai, the file's `modelspec` entry, the linked RulZ AI Trainer run, the names and
  shapes of the file's layers, other header entries. If none is recognised, the file's own text is shown as it is.
- The panel shows **In the file: ...** when the file's own text differs from the name, and the search finds that text
  too.
- A header entry that the layers prove wrong is passed over, and a later entry can make the name more exact. An entry
  the layers cannot disprove still counts, right or wrong. Some names stay general (*Wan*, *FLUX.1*). By their layers,
  Pony, Illustrious and NoobAI look like SDXL. GGUF files have no layer rules. The layer rules were proven on public
  models, not on yours. Set the right name by hand where it is wrong.
- Kinds with a folder of their own since 0.18.0: Style model, Model patch, Latent upscaler, Audio encoder,
  Hypernetwork, GLIGEN, PhotoMaker and IP-Adapter.
- Your choices are kept in `overrides.json` in the data folder. If it cannot be read, nothing can be set and a message
  at the top of the page offers **Use the backup** when the backup is good.
- **Accept** in **Problems** copies your choice to the new contents.

</details>

### Trigger words, pictures and notes (since 0.3.0)

- **Trigger words:** for a file found on Civitai the detail panel shows its type and trigger words, each with a copy
  button, plus **Copy all**. A linked run's trigger word has a copy button too.
- **Preview picture:** a picture next to the model with its name, otherwise the sample pictures of the linked Trainer
  run. Click it for a large view. Civitai pictures are only fetched when **Settings > Download Civitai preview
  pictures** is on (off by default): one picture per model, at most 10 MB, only from civitai.com, kept in the app's data
  folder, never next to your models.

  Pictures Civitai marks as mature stay blurred until you click **Show**. **Remove downloaded previews** in Settings
  deletes them after a confirm. Shortcuts (links) next to a model are not followed.
- **Notes, tags and a favourite star** for each file. They belong to the file's content (its hash), so they follow it
  through renames, moves and copies and survive **Rebuild index**; a file needs a hash first. The Library has a
  **Favourites** filter and a tag filter, and the search also finds words in notes and tags.

### Pickle warning (since 0.3.0)

`.ckpt`, `.pt`, `.pth` and `.bin` files can run code when a program loads them. After hashing has finished, the app
reads what such a file refers to, without ever loading it. A file that refers to something that can run commands gets
the flag **Unsafe pickle**, a red icon and an entry in **Problems**.

Unusual references (common in some training checkpoints) or a check that could not finish give an amber icon. The detail
panel lists what was found. Prefer a `.safetensors` version where one exists; the check is a warning, not a guarantee.

Since 0.13.8 it also checks PyTorch's very old tar format, and gives amber for a zip that PyTorch and the app could read
differently.

Since 0.4.0 the check is stricter: it reads the whole file the way Python's own loader would, also for files that look
like safetensors or GGUF, and a check that hits a size limit gives amber, never "ok". Every pickle file is checked
again once after updating, so some icons may change.

## Hashes, duplicates and damaged files

Every file is hashed in the background, so copies of the same model and damaged copies are found.

<details>
<summary>More details</summary>

The app works out each file's SHA-256 in the background (**Hash all** in the top bar, **Pause** to stop for a
while). A hash is remembered until the file's size or modified time changes. **Hash all** and the automatic hashing
only cover folders that are turned on in **Settings**.

Hashing starts by itself after each scan while **Settings > Hashing and Civitai > Hash new or changed files
automatically after each scan** is on, which it is by default. The first time, that means reading every model file once:
smallest files first, so LoRAs are done early and big checkpoints last.

On a large library (around 1 TB) expect it to run for an hour or so; the app stays usable meanwhile, and later starts
only hash new or changed files. In a test, 208 LoRAs and cache files (87 GB) took about 2 minutes on a fast SSD with
part of them still in memory.

- **Duplicates** lists files with the same SHA-256 in more than one place, biggest waste first.
- **Problems** lists:
  - **Damaged?**: a header that cannot be read, or a file shorter than its header says (a cut-off download).
    Hugging Face cache links whose file is missing (an unfinished download) show here too.
  - **Copies differ**: the same file (same name, size and header) in two sources, or in folders of the same name,
    with different bytes. One of the copies may be damaged.
  - **Hash mismatch**: a Hugging Face cache file whose SHA-256 differs from the one the cache stored for it.
  - **Changed on disk** (since 0.6.0): the disk health re-check read the file again and got a different SHA-256,
    while its size and modified date stayed the same. See *Disk health re-check* below.

Files listed there are never removed. A file that is **Changed on disk** can be repaired (see *Repair from a healthy
copy*). Some Hugging Face caches store files under a name that is not
their SHA-256; those files are not checked.

</details>

### Keeping copies on purpose (since 0.20.0)

On the **Duplicates** tab, **Keep these on purpose** marks a group whose copies you want, so it no longer counts as
waste.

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
- Keeping changes no file.

</details>

## The Space tab (since 0.6.0)

Shows where your disk space goes: the total, then size and file count by source, by kind and by base model, the 20
biggest files, the space duplicates waste and what **Empty all** in **Holding** would free.

Since 0.15.0, with WSL folders, a **WSL disk** card shows how much room the Windows drive under WSL really has.

<details>
<summary>More details</summary>

- **WSL disk:** WSL keeps its files in one disk file (`ext4.vhdx`) on a Windows drive, and can report far more free
  space than that drive has. The card shows the size of the disk file, the space used inside WSL, the free space on the
  Windows drive, and about how much Windows still holds for files deleted inside WSL (an estimate).
- Deleting files or emptying Holding inside WSL does not make the disk file smaller. The app never shrinks it and never
  stops WSL.
- A move from Windows into WSL (also from the **Downloads inbox**) warns when that drive has less free than the files
  plus 1 GiB. It does not refuse, because WSL can reuse space already inside the disk file.
- In the new look, the WSL meter in the left rail also shows the free space of that Windows drive.
- Each list has a bar for its share of the total. Files with no base model are under *Unknown*.
- Click one of the 20 biggest files to open it in the Library. The duplicates line shows the 10 groups that waste the
  most and links to **Duplicates**; the Holding line links to **Holding**.
- Each real file counts once: a link (symlink or junction) to another listed file adds nothing. **Hard links count as
  copies**, because the app sees them as separate files.
- Only folders that are turned on in **Settings** are counted. The tab only looks: nothing on it changes a file.

</details>

## Disk health re-check (since 0.6.0)

Finds files whose bytes changed on the disk while their size and modified date did not: a sign of a failing disk or
memory errors. A re-check never changes a file. It is off until you turn it on in **Settings**.

<details>
<summary>More details</summary>

- **What it does:** files that already have a hash are read again and compared with the stored hash.
  - The read comes **from the disk, not from the operating system's cache**: on Windows with unbuffered reads, in WSL
    by telling the system to drop the file from its cache first. Otherwise a damaged file could look fine because a
    good copy is still in memory.
  - Files are taken oldest check first, then smallest first, until the run has read its budget (200 GB by default).
    The next run carries on where this one stopped.
- **How it runs:** it uses the hash worker, but only while no file is waiting to be hashed. **Pause** works for it
  too, and the top bar says *Re-checking*.
- **What it writes:** only its own result in the index. It never changes a file and never changes a stored hash.
  - A file that changed while it was read, or could not be read, is reported as an error, never as "changed".
- **When it finds a change:** the file gets **Changed on disk** in **Problems**, and the detail panel shows both hashes
  and when the file was last re-checked. In **Problems**:
  - **Hash again** re-checks just that file, to rule out a one-off read error.
  - **Accept the new contents** (after a confirm) makes the new hash the file's hash, but only if the file on disk
    still has exactly the size and date the re-check saw. Notes, tags and favourite are copied to the new hash when it
    has none. The old hash keeps them too, because another copy may still have the old, good contents.
  - **Repair from a healthy copy** (since 0.17.0) replaces the file with a checked good copy. See below.
- **Settings, Disk health re-check:**
  - **Re-check every N days**: 0 means never, the default; otherwise 1 to 365.
  - **Read at most N GB** per run: 10 to 100,000.
  - **Re-check now** starts a run.
  - A line shows the last run (date, files checked, GB read, changes found) and when the next one is due.
  - A scheduled run starts only when nothing else is running, and never in the first minute after start.

</details>

## Repair from a healthy copy (since 0.17.0)

A file flagged **Changed on disk** can be replaced by a checked healthy copy: press **Repair from a healthy copy** in
**Problems**. The damaged file is kept in **Holding**. **Not tested on real Windows or WSL drives by the author.**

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

## Workflows: Used by and Check a workflow (since 0.7.0)

The app reads your ComfyUI workflow files (it never changes them) and tells you which workflows use each model, which
models no workflow uses, and what a workflow needs that you do not have.

- **Used by:** the detail panel of a model says *Used by 3 workflows* with their names, or *Not used by any workflow
  in your workflow folders*. Nothing shows while no workflow folder is turned on.
- **Never used:** a chip on the Library tab that lists files no workflow names. It shows only once every workflow
  folder has been read completely. **It only knows the workflow folders listed in Settings**: models named only in
  prompt text, loaded by a custom node under another name, or used by workflows kept elsewhere or not saved are not
  seen, so check before you delete.
- **Rename, Move and Delete** name up to 10 of the workflows that would stop finding the file.
- **Missing (since 0.14.0)** is a tab, and a view of **Clean up** in the new look. It lists every model your saved
  workflows name that ComfyUI may not find, with the workflows that need it. Each one says where the file is and offers
  one step:
  - **Only on Windows** or **Only in WSL:** ComfyUI was found on the other side. **Show in Library**.
  - **In Holding:** **Restore** puts it back after the usual confirm dialog.
  - **In your Downloads inbox:** **Open the Inbox**.
  - **In another folder:** a file with that name is somewhere else in your library. **Show in Library**.
  - **In your backup:** the file was not found, but you have a backup of it. **Copy back** (since 0.16.0).
  - **Not found** in the scanned folders: the same download or search links as **Check a workflow**.

  A banner says when the list may be incomplete: a folder that was not read, a folder that is turned off, a running
  scan, or WSL not answering. The list is read when you open it, with **Refresh**, and after a scan or a file action.
  Files under 1 MB in `.bin`, `.pt` or `.pth` are not listed by the app, and switched-off nodes in a workflow still
  count, so a model can be listed that you do not need.
- **Check a workflow:** a button on the Library tab. Give it a workflow file (`.json`) or a picture made by ComfyUI
  (`.png`, up to 32 MB) and it lists every model the workflow names: **Have** (which of your files, Windows or WSL),
  **Missing**, or *Not in the same place as ComfyUI*.

  Missing models get a link to the address stored in the workflow (only `https` on huggingface.co, civitai.com or
  github.com) or to a Civitai and a Hugging Face search. Links open only when you click them; the file is read in memory
  and not saved.

<details>
<summary>More details</summary>

- A workflow is matched to a file by the model name in it (the usual node settings, the model list ComfyUI keeps in a
  node, and nodes inside subgraphs). A file counts when its path ends with the model folder and that name
  (`loras/flux/x.safetensors` for `flux/x.safetensors`). `\` in a name is read as `/`; case is ignored for Windows
  files and respected for WSL files. A file that only has the same bare name somewhere else is marked **possible**.
- If a workflow folder could not be read fully, Used by still shows what was found, the panel says the list may be
  incomplete, and **Never used** is hidden.
- **Export CSV** has a `used_by` column: the number of workflows that use the file (empty when no workflow folder is
  read).
- Up to 10,000 `.json` files per folder are read; links are not followed; a file is read again only when its size or
  modified time changed. A file that cannot be read (damaged, not a workflow, over 32 MB) is listed with no model
  names.

</details>

## Rename, move and delete

Rename, move or delete model files, with their side files. Every action first shows what it will do and waits for your OK; nothing is overwritten, and deleted files wait in a holding folder.

<details>
<summary>More details</summary>

Select a file in **Library** and use **Rename**, **Move** or **Delete**. The **Duplicates** tab has **Delete this
copy** on each copy, never on the last one. Every action first shows a plan: every file it touches with its size,
where it goes, warnings, or why it is refused. Nothing happens until you confirm. If the files changed since you
looked, the app shows the new plan and asks again.

- **Side files travel with the model:** a preview image, `.json`, `.yaml`, `.txt`, `.civitai.info` and similar files
  with the model's name go with it. When two models share a name (`x.safetensors` and `x.gguf`), their side files stay
  where they are.
- **Nothing is overwritten:** an action is refused as a whole when any target name already exists.
- **Rename** keeps the extension. ComfyUI workflows that use the old name need the new one, and a LoRA moved out of
  its Trainer job folder keeps its run link only through its hash.
- **Move within one drive** is a plain move. **Move to another drive, or between Windows and WSL,** copies the files,
  reads the copy back from the disk (since 0.4.1 also on Windows, past the file cache; on a network drive the server may
  still answer from its own cache) and checks it against an independent SHA-256 of the original (hashing it first if
  needed).

  Only then does the original go to the holding folder. If the copy does not match, the copy is removed and the original
  is kept: that can mean disk or memory damage, and **Hash the original again** lets you retry. A move can be cancelled;
  the half-made copy is removed.
- **Delete** moves the files to the holding folder on the same drive (a hidden `.rulz-model-trash` folder at the top
  of a Windows drive, or in your WSL home folder; for a folder that is a link or junction to another local drive, on
  that drive). It frees no space yet. Drives without file permissions (FAT/exFAT)
  and network paths cannot hold files, so delete is not offered there.

</details>

## The Holding tab

Deleted files wait here until you empty it or 30 days pass (you choose how many), so you can still restore them. The
damaged file of a repair also waits here, but is never removed automatically.

<details>
<summary>More details</summary>

**Holding** lists deleted files and the originals of files moved to another drive: name, original path, size, why it
is there, when it was held and when it will be removed for good.

- **Restore** puts the files back where they were (or under a new name if that name is taken), as long as that folder
  is still one of the app's sources and switched on. Rescan afterwards to list them again.
- **Empty** and **Empty all** remove entries for good, after a confirm that lists every file and the total size.
  **Empty all** removes the entries that can be removed and lists the ones it leaves.
- **The damaged file of a repair** has no removal date. Auto-empty and **Empty all** leave it. Only **Empty** on that
  entry removes it.
- **Auto-empty:** at each start, entries older than **Settings > Keep deleted files for N days** (default 30; 0 = keep
  until you empty them; up to 3650) are removed for good, but only when the settings file was read without a problem
  at that start. On a first start, or after a settings problem (see **If something goes wrong** below), nothing is
  removed automatically. Since 0.4.0 it removes a file only if it is the very file that was held (same size, date and
  file id).
- **Entries with a problem** are shown with a note and are never removed automatically:
  - A damaged entry has **Restore** and **Empty** switched off.
  - An entry whose move into Holding did not finish keeps **Restore** but has **Empty** off. When none of its files are in
    the holding folder there is nothing to restore, and **Empty** takes the entry off the list (since 0.13.8).
  - An entry with files missing can still be emptied by hand.
- Holding folders are private to your Windows account (and to your user in WSL).
- Since 0.3.0 a line says how much space **Empty all** would free, a search box filters the list by name or original
  path, and **History** shows the last 500 file actions from `actions.log` with their result.

</details>

## Keep one copy of each and the Runs tab (since 0.9.0)

Move many files to Holding in one go: all but one copy of each duplicate, the epochs of a Trainer run you do not
want to keep, or (since 0.21.0) the files you tick in the Library. The same plan, confirm and checks as **Delete** apply to every file.

<details>
<summary>More details</summary>

**Keep one copy of each** (on the **Duplicates** tab) picks one copy of every duplicate group to keep and moves the
others to Holding. Choose how the kept copy is picked:

- **Keep the copy in a folder**: the copy in the source you choose (if a group has none there, the oldest).
- **Oldest**, **Newest** or **Shortest path**.

The plan lists every group, the kept copy, the copies that go, and the copies left alone with the reason. Untick a
copy to leave it where it is. Left alone are:

- Hugging Face cache files: they are look-only, never kept and never moved, because the cache can remove its own
  files and taking one out breaks its download. A model that is both in the cache and in a model folder keeps both
  copies; free that space with Hugging Face's own `hf cache delete`.
- Links (the file they point to is handled instead), files with a problem flag, files whose hash is not current, and
  files in sources that are turned off.
- A copy that is the kept file seen through another path. Hard-linked copies show **Frees no space**.

**The Runs tab** shows each RulZ Trainer run that saved at least two model files, with its job name, date, trigger
word and model type. Each file has a tick: ticked ones are kept, and **Move the others to Holding** moves the rest.
A copy of a kept epoch found elsewhere (same SHA-256) can be ticked with **Move this copy too**.

Since 0.19.0 each file on the **Runs** tab shows the likeness score RulZ AI Trainer recorded for it, and the highest of
its run has the badge **Highest likeness**. These are the smoothed probe scores of the Trainer's chart: compare them
only within one run.

A file has no score when the Trainer did not probe at its step. Face-only, body-only, held-out and one person's own best
files never get the badge. In a race each file uses its own configuration's scores; with several people the score is the
weakest person's. No tick changes because of a score.

How a batch runs:

- The app never moves the last copy of a model, checks every file again just before it moves it, and refuses the
  whole batch if the files changed since the plan (it shows the new plan).
- Files are moved one at a time. **Cancel** stops after the file being moved now; files already moved stay in
  Holding. The batch stops at the first file that fails, and the result lists what was moved, not moved and why.
- After each move the app checks that the kept copy is still there and is the same file. If the kept copy turns out
  to be the moved file itself (two paths to one file), the file is put back at once.
- **Not checked:** when that check cannot be finished (for example WSL stopped answering), the moved file stays in
  Holding marked **Not checked**, the batch stops, and History lists it. Such entries are never removed by
  auto-empty or **Empty all**; **Empty** on one asks first. Check that the kept copy is fine, then restore or empty
  it by hand.

</details>

## Downloads inbox (since 0.10.0)

Turn it on in **Settings > Downloads inbox** by choosing the folder your browser saves models to (**Use my Downloads
folder** fills it in). The **Inbox** tab lists the finished downloads in that folder, suggests a ComfyUI folder for each
and moves the ones you tick. Nothing moves on its own.

**It needs a ComfyUI folder the app found itself** (`~/ComfyUI/models` in WSL). A folder you add by hand, such as a
ComfyUI install on Windows, is scanned but cannot be the destination.

<details>
<summary>What the list shows</summary>

Only files at the top level of the folder are listed.

- **Ready means finished.** A file is listed only after it has been unchanged for 60 seconds, is not empty, and has no
  `.crdownload`, `.part` or similar partial file beside it. **Waiting for downloads to finish** lists the files that are
  not ready yet and why. **Check now** looks at the folder at once; otherwise it is checked every 30 seconds.
- **Proof that the whole file is there.** The app checks this from the file's own structure for `.safetensors`, `.sft`,
  `.gguf` and PyTorch files (`.ckpt`, `.pt`, `.pth`, `.bin`) in the format PyTorch has used since version 1.6.
- **Maybe unfinished:** older PyTorch files and `.onnx` cannot be proven that way. They are never ticked, never hashed and
  cannot be moved by the app (on the Library tab only **Delete** is offered for them). Move them by hand if you know they
  are complete.
- **A suggested folder** for each file: from its Civitai type when the lookup finds it, otherwise from what the file
  contains. The destination (source and sub-folder) can be edited. A file without a suggestion needs a folder before it
  can be ticked.
- **Needed by (since 0.14.0):** when a saved workflow is missing a model with this file name, the row names the workflow and suggests the folder it asks for, such as `loras/flux`. The file is left unticked, with the reason, when workflows name different folders, when the folder does not fit the kind of model, or when nothing else tells what kind it is. You can always edit the destination.
- **Files you already have** show where the other copy is, with **Move to Holding** for the copy in Downloads.

</details>

<details>
<summary>How Move ticked works</summary>

- **Move ticked** shows one plan for all ticked files (from, to, size, side files, refusals, warnings, free space per
  drive) and moves nothing until you confirm.
- Before each file the app checks again that it is still finished and unchanged and that the destination is still free.
  The first problem stops the batch, and the dialog lists what was moved and what was not, with the reason.
- **Cancel** stops after the file in progress.
- A move to another drive or into WSL copies, verifies and puts the original in Holding, so the space in Downloads comes
  back when Holding is emptied.
- The batch is listed in **History** as **Move from Downloads (batch)**.

</details>

<details>
<summary>Settings and limits</summary>

- **Put models into** picks the ComfyUI source the models go to when there is more than one.
- The inbox folder may not be inside, or contain, one of your other sources.
- The inbox is not a source: its files are not in the Library totals, and **Keep one copy of each** never touches them or
  keeps one of them.

</details>

## Backup (since 0.16.0)

Keep checked copies of chosen models in a folder on another drive, and copy them back when you need them. It is not
scheduled, and it has not yet been tried on a real USB drive or with a real WSL disk.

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
<summary>What it protects against, and what not</summary>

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

</details>

<details>
<summary>More details</summary>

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

## Civitai and Hugging Face names

**Look up on Civitai** in the detail panel asks civitai.com which model and version the file is. Only the file's
SHA-256 is sent, so the file must be hashed first. **Settings > Hashing and Civitai** can look up every hashed file
automatically (**Look up hashed files on Civitai automatically**; off by default), or once with **Look up all hashed
files on Civitai**.

Answers are kept for 30 days. While that lookup runs, a line under the button shows how far it
is. If Civitai asks the app to slow down, the lookup waits and tries the same file again; a run that stops says why
on that line.

### Update available (since 0.8.0)

Turn on **Check Civitai for newer versions** in **Settings > Hashing and Civitai** (off by default) and the app tells
you when Civitai has a newer version of a model you have. It only checks files it already found on Civitai, asks at
most once a day per model, and sends only the Civitai model number (no file names, paths or contents).

- The detail panel shows **Newer version on Civitai** with its name and date, "+N more" when there are several, a note
  when the base model differs, and **Open the new version** (opens civitai.com in your browser).
- The **Update available** chip on the Library tab lists those files. **Export CSV** has an `update_version` column.
- It runs after each Civitai lookup and once a day while the app is open (not in the first 2 minutes), never while
  a lookup is running. **Check for updates now** starts it at once; the line below it shows progress and the last
  check. Turning the switch off stops a running check before its next request.
- Nothing is downloaded and no file is changed: download the new version yourself.

Files in the Hugging Face cache are named after their repository and file from the cache's own folders. There is no
network lookup for Hugging Face.

## LoRAs and training runs

A LoRA inside a RulZ AI Trainer job folder is linked to that run (job name, date, trigger word from the run's
settings). A copy elsewhere, for example in ComfyUI's `loras` folder, is linked by its SHA-256 once both copies are
hashed. The LoRA files themselves do not carry the run or the trigger word: the Trainer leaves those out of the file
on purpose.

## The new look (preview, since 0.12.0)

0.12.0 adds a preview of the new look of the RulZ AI Tools Suite. Click **Try the new UI** in the top bar to open it;
**Settings > Appearance > Back to the old UI** goes back. The choice is kept for every browser tab and the next
start. Switching draws the page again but keeps the page you were on, your search, the Library's filters and the
selected file; scans, hashing and file actions carry on.

![The new look](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Model-Library/docs/screenshots/07-new-look.png)

- **The left rail** has five places: **Library**, **Inbox** (while the Downloads inbox is on), **Clean up** (the
  Duplicates and Problems views, each with a count, Missing, Runs and Backup), **Space** and **Holding**. Its foot has **Help**, the theme and
  **Settings**. On a window under 1240 pixels wide the rail shows icons only; under 700 pixels the places move to a
  bar at the bottom.
- **What runs now** (a scan, hashing, a re-check, a file action) shows in the rail on every page, with **Pause** and
  **Cancel**, and under it the free space of each drive that holds a folder you scan. In a narrow window it is a ring:
  click it for the text and the buttons.
- **Search** is in the rail; **Ctrl+K** jumps to it.
- The Library has **Rescan** and **Hash all** at the top, and **Check a workflow** and **Export CSV** in its **...**
  menu. The selected file's panel stays beside the table; on a narrower window it slides in from the right.
- **Settings** is a page with a tile for each section. **Appearance** has the **page size** (75% to 110%, 90% by
  default), kept for this browser only.

Everything the app does is the same in both looks.

## Settings and data

Settings, the index and the logs are kept in the data folder, separate from the program:

| Where the app runs | Data folder |
| --- | --- |
| Windows | `%APPDATA%\RulZ-Model-Library` |
| WSL or Linux | `~/.config/rulz-model-library` |

Set `RULZ_ML_HOME` before starting to use another folder.

**The app listens on `127.0.0.1` only** and refuses requests that name another host or come from another site.
`--host 0.0.0.0` makes it listen on the network (not recommended: anyone who can reach the port can see your model
library).

<details>
<summary>Files in the data folder</summary>

- `settings.json`, and `settings.json.bak` (a copy of the last good settings, since 0.2.1).
- `index.sqlite`: the index.
- `app.log`, and `actions.log` with every rename, move, delete, restore and empty. `actions.log` is started afresh when it
  passes 5 MB; the previous one is kept as `actions.log.1`.
- `notes.json` and `notes.json.bak` (notes, tags and favourites, since 0.3.0). If `notes.json` cannot be read, the app
  leaves it untouched, notes become read-only and a message offers **Use the backup** when the backup is good.
- `previews`: downloaded Civitai pictures (since 0.3.0).
- `overrides.json` and `overrides.json.bak`: the base models and kinds you set (since 0.18.0).
- `keep-both.json` and `keep-both.json.bak`: the duplicate groups you keep on purpose (since 0.20.0). If
  `keep-both.json` cannot be read, the app leaves it untouched, no group counts as kept and a message offers **Use the
  backup** when the backup is good.
- `backups.json` and `backups.json.bak`: the list of your backups and their last results (since 0.16.0).
- `repairs.json` and `repairs.json.bak`: the repairs that are not finished (since 0.17.0). If this file cannot be read,
  the app leaves it as it is, starts no repair and says so.
- `app.lock`: an empty file that lets the app tell it is already running (since 0.2.1).

</details>

<details>
<summary>Settings explained</summary>

- **WSL distro**: Auto-detect picks the distro that holds ComfyUI, else the default one. The distro is chosen once
  when the app starts: a change in Settings is saved and takes effect after you restart the app, which then clears
  the WSL part of the index and rebuilds it with a scan.
- **Appearance** (also the switch in the top bar) chooses the dark or light theme.
- **Rescan** on each folder (since 0.3.0) reads just that folder again. **Rescan automatically every N minutes**
  (0 = never, the default; otherwise 5 to 1440) rescans in the background; it waits while a scan, a file action or
  hashing runs.
- **Disk health re-check** (since 0.6.0): **Re-check every N days** (0 = never, the default), **Read at most N GB**
  per run (200 by default), **Re-check now** and the last run's result. See *Disk health re-check* above.
- **Workflow folders** (since 0.7.0): the folders whose ComfyUI workflow files the app reads, kept apart from the
  model folders.
  - At the first start that has none, and with **Find workflow folders**, the app adds the `user/<name>/workflows` and
    `user/<name>/subgraphs` folders of the ComfyUI installs it detected.
  - **Add a folder** takes a Windows or WSL path; each folder has an on/off switch, **Rescan** and **Remove** (removing or
    turning off only forgets what was read).
  - Workflows are read at every full scan and by the folder's own **Rescan**.
- **Rebuild index** (*Index*, since 0.2.2) makes a new, empty index **the next time you start the app**, and that start's
  scan fills it again.
  - Every file is hashed again (the confirm window says how much data that is) and Civitai details are fetched again.
  - The old index is not deleted: it stays in the data folder as `index.sqlite.before-rebuild-<date>`. Your model files
    are never touched.
  - Until you restart, Settings says a rebuild is waiting and offers **Cancel the rebuild**.
- If `settings.json` lists the same folder twice under one id, the second entry is ignored and the Settings tab says
  so once.
- To allow another host name, set `RULZ_ML_ALLOWED_HOSTS=name1,name2` before starting.

</details>

## If something goes wrong

The app tells you in these cases, mostly with a message at the top of the page.

- **The settings file could not be read.** Until this is solved the app changes nothing: no folders are scanned, no files
  are hashed or removed, and deleted files stay in the holding folders. Use one of the buttons, then restart the app:
  - **Use the backup from \<date\>**: the last good copy of the settings; only when one exists.
  - **Start with default settings**: your folders are detected again, and deleted files are not removed automatically
    until you set the number of days in **Settings**.

  If the message says another program may be using the file, close that program and start the app again.

  <details>
  <summary>When it happens and what is kept</summary>

  - `settings.json` is damaged, in use by another program, has a folder list the app cannot read, or is missing while a
    backup of it exists.
  - Both buttons keep the file that could not be read next to it as `settings.json.broken-<date>`.
  - **Start with default settings** also keeps a copy of the backup as `settings.json.bak.broken-<date>`, so the earlier
    settings are never thrown away.

  </details>
- **The library index was damaged, so a new one was made.** The damaged index is kept as
  `index.sqlite.broken-<date>` in the data folder, and your folders are scanned again. Every file is hashed again
  (automatically when automatic hashing is on, otherwise with **Hash all**). Your model files are not touched.
- **These settings could not be read.** One value in `settings.json` was not usable (for example the port). The app uses
  the default for it, and old deleted files are not removed automatically until you change any setting and start the app
  again. If it was the number of days to keep deleted files, deleted files are kept until you empty them; confirm the
  number on the **Settings** tab (press Enter in the field) to save it.
- **The app cannot listen on the address ...** The address in the settings (`host`) or after `--host` is not one of this
  PC. Correct it, or start with `--host 127.0.0.1`.
- **The start window says Python 3.11 or newer is needed.** Install it and start again. The app makes its environment
  (`.venv` or `.venv-linux`) again by itself when the old one cannot be used.
- **Holding says some folders could not be read.** WSL did not answer, or a drive could not be read. The files there are
  still held: open the tab again to try again.
- **Starting the app twice.** The second start opens the running copy and exits. If it says the first copy did not
  answer, close the first copy or wait until it has finished starting, then try again.

## Recent versions

- **0.21.6:** On the **Inbox** tab of the old look, **Move ticked** is the only solid red button; **Rescan** is an
  outline there. Headings are in normal letters instead of capitals.
- **0.21.5:** **Fixes from an audit of the screens.** Success, warning and error messages are readable in both themes.
  Removing a folder to scan asks first, because its file hashes are forgotten. The keyboard keeps its place after common
  actions, and the new look's Help panel takes the focus and closes with Esc. A narrow window no longer hides header
  buttons or squeezes folder paths. Tick boxes, switches, bars and dialogs have names for screen readers.
- **0.21.4:** **Speed fixes from an audit.** With 20,000 files, ticking a file takes about 0.14 s instead of 0.9 s, and
  turning a page about 0.1 s instead of 0.6 s. Clicking a file while others are being hashed shows its details in about
  0.1 s instead of 1 to 3 s.

  The **Runs** tab opens much faster with many sample pictures and shows 20 runs at a time, and the **Backup** and
  **Downloads** dialogs show 100 files at a time, both with **Show more** (an action still covers all files). (Times
  measured on a Linux server's processor.)

<details>
<summary>Versions 0.13.5 to 0.21.3</summary>

- **0.21.3:** **Speed fixes from an audit.** The first scan of a folder with many LoRAs takes about a fifth less time.
- **0.21.2:** **Fixes from an audit of the screens.** File names in the Library, the biggest files on the Space tab and the preview
  pictures open with the keyboard. Pressing a filter keeps the keyboard on it, and buttons show when they have it.
- **0.21.1:** **Fixes from an audit.** With thousands of files the page no longer freezes for seconds after each change, and
  the Duplicates, Problems and Holding tabs and the move dialogs show 100 entries at a time with **Show more** (totals and
  actions still cover the whole list). When a file is renamed, moved or deleted, links to it are marked broken at once, so
  they no longer show up as a false duplicate. The app also starts faster on Windows.
- **0.21.0:** **Tick several files.** Tick files in the Library and favourite them, add or remove a tag, or move them to
  Holding together. Only files you can see stay ticked, and the list before a move says when no healthy copy of a file
  would be left. See *Tick several files* above.
- **0.20.0:** **Keep copies on purpose.** A duplicate group whose copies you want can be marked on the **Duplicates**
  tab. It then has no **Duplicate** flag, is not counted as waste, and **Keep one copy of each** skips it. A new, moved
  or renamed copy brings the group back. No model file is changed. See *Keeping copies on purpose* above.
- **0.19.0:** **Likeness scores on the Runs tab.** Each file of a Trainer run shows the likeness score the Trainer
  recorded for it, and the highest of the run has a badge. No file is ticked or moved because of it. The scores were
  checked against records and files made by hand from the Trainer's code, not yet against real training runs. See
  *Keep one copy of each and the Runs tab* above.
- **0.18.0:** **Base model and kind.** The base model is now one clean name (FLUX.1 dev, SDXL, Wan 2.2 14B ...), the
  detail panel says where it comes from, and you can set it and the kind by hand. More ComfyUI folders have their own
  kind. The first scan after the update reads the header of every safetensors and GGUF file once more; no file is hashed
  again. The names from a file's layers were proven on public models, not on yours. See *Base model and kind* above.
- **0.17.0:** **Repair from a healthy copy.** A file flagged **Changed on disk** can be replaced by a verified copy from
  your library or your backup. The damaged file goes to **Holding** and stays until you empty it yourself. A repair that
  is cut off is finished, undone or reported at the next start. If ComfyUI has the model loaded, restart it. Not tested
  on real Windows or WSL drives by the author. See *Repair from a healthy copy* above.
- **0.16.0:** **Verified backup.** The new **Backup** tab (a view of **Clean up** in the new look) copies chosen models
  to a folder on another drive, reads every copy back and compares it, checks backups later and copies them back
  without overwriting. **Missing** offers **Copy back** for a file you have a backup of. Not yet tried on a real USB drive
  or with a real WSL disk. See *Backup* above.
- **0.15.0:** **True free space for WSL.** The **Space** tab has a **WSL disk** card and the new look's WSL meter shows
  the free space of the Windows drive holding WSL's disk file. A move into WSL warns when that drive is too full.
  The **Space** page also fits narrow windows now, and a drive scanned only through `/mnt/` in WSL has its own meter.
- **0.14.0:** **Missing models.** The new **Missing** tab lists the models your saved workflows name that ComfyUI may not
  find, says where each one is (Holding, Downloads, another folder, the other side, or not found) and offers the next
  step. The **Inbox** now shows **Needed by** on a download that a workflow is missing, and suggests that workflow's
  folder.
- **0.13.8:** Fixes from an audit.
  - The check for unsafe code no longer passes some specially made `.pt` and `.ckpt` files. Every such file is checked once
    more after updating.
  - The app starts again by itself after a first start that was cut off or a Python that was replaced, and says so when
    Python is older than 3.11.
  - **Holding** says when a holding folder could not be read, instead of showing it as empty, and an entry whose files never
    moved in can be taken off the list.
  - When a program held the app's index for more than 30 seconds, pages could keep showing old data until a restart. They
    no longer do, and a rename, move or delete that worked now says so.
  - Delete and moves to another drive work for a Windows folder that is a junction to another drive.
- **0.13.7:** A safety fix for **Check a workflow**. A specially made workflow file could show a link named after
  huggingface.co, civitai.com or github.com that a browser opens on another site. The app now refuses such an address and
  shows the two searches instead. Normal download links work as before.
- **0.13.6:** Uses less memory, with the same results. In our test with 20,000 files the app's file list takes about 84 MB
  instead of 230 MB, and about 100 MB instead of 285 MB at most while it is refreshed. **Hash all** and the check of old
  PyTorch files (`.pt`, `.pth`, `.ckpt`) for unsafe code also need much less, and each open browser tab holds the list
  once instead of twice.
- **0.13.5:** Faster, with the same results. The app opens about one and a half seconds sooner in our test (its page no longer waits for the
  start scan, which now begins two seconds after the app is up). Scans of a big library, linking LoRAs to their training
  runs and hashing are faster: large files are read ahead while they are hashed. **Move to Holding** for many files from
  one big folder, the Downloads inbox and the **Runs** tab open much faster.

</details>

<details>
<summary>Older versions</summary>

- **0.13.4:** **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started
  while it was shutting down. Before, such a program could stay running after the app was gone.
- **0.13.3:** Less work with a big library. A rescan that finds nothing new no longer redraws the page over and over.
  While files are hashed or moved the list is redrawn less often, so with thousands of files a new hash can show a few
  seconds later; the last change always shows.

  The page opens faster when there are many duplicates or problems. **Move to Holding** and **Keep one copy of each**
  are faster for many files. Checking an old `.pth` or `.ckpt` file for unsafe code needs far less memory.
- **0.13.2:** Fixes from an audit. **Keep one copy of each** could not be confirmed (its second window closed at once),
  and open Rename, Move and Delete windows could close by themselves. Files you deleted stay in **Holding**, and are
  removed after the set days, when you remove the last source on a drive and when a WSL source is a link to a Windows
  drive.

  A file found changed on disk keeps that flag after a rename or a move. One damaged file no longer stops a whole source
  from being listed. A model that a WSL link shares with Windows is no longer called a duplicate. LoRAs in rgthree's
  Power Lora Loader count as used.

  In a narrow window you can search, pause and cancel. A copy that is already running is found behind a proxy too. If an
  older version left deleted files out of the **Holding** tab, they are listed again, and those older than the set days
  are removed at the next start.
- **0.13.1:** **Starts behind a proxy again.** On a PC with an HTTP proxy set, the tray icon asked the proxy about
  this PC, took a free port for a taken one and did not start the app. It now asks this PC directly. A program on the
  port that is not a web server no longer stops the tray icon with an error.
- **0.13.0:** Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes.
- **0.12.0:** **A preview of the new look**: **Try the new UI** in the top bar opens it (see [The new look](#the-new-look-preview-since-0120)); **Back to the old UI** in Settings goes back. Nothing else changes.
- **0.11.1:** **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself.
- **0.11.0:** The launcher (1.39.0 or newer) can stop this app: **Stop** on its page in the launcher asks the tray icon to quit. If a job is running, or the app does not say whether one is, the tray asks first on its own Yes/No box (**No** keeps it running). **Quit** on the tray icon now also asks when it cannot tell whether a job is running.
- **0.10.0:** **Downloads inbox**: point the app at your Downloads folder and the new **Inbox** tab lists finished model downloads with a suggested ComfyUI folder; **Move ticked** moves them in one checked batch. Only files whose format proves them complete are offered; old-format PyTorch files and `.onnx` stay unticked and offer only Delete.
- **0.9.0:** **Keep one copy of each** on the Duplicates tab (keep the copy in a folder, oldest, newest or shortest path; the others go to Holding in one batch) and the **Runs** tab (tick the Trainer epochs to keep, **Move the others to Holding**). Every move is checked against the kept copy; a move whose check could not finish stays in Holding as **Not checked** and is never emptied automatically. Hugging Face cache files are left alone.
- **0.8.1:** **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running.
- **0.8.0:** **Check Civitai for newer versions** (opt-in): **Update available** in the detail panel with a link to
  the new version, an **Update available** chip and an `update_version` CSV column. With it on, the Civitai model
  number of matched files is also sent to civitai.com.
- **0.7.0:** **Workflow folders** in Settings, **Used by** in the detail panel, the **Never used** chip, workflow
  names in the Rename, Move and Delete warnings, a `used_by` CSV column, and **Check a workflow** (which models a
  workflow or ComfyUI picture needs, which you have, and links for the missing ones). Workflow files are only read.
- **0.6.1:** **Accept the new contents** no longer refuses a file whose modified date on disk differs from the stored one by
  less than 2 ms (the same rule the rest of the app uses); in 0.6.0 such a file could never be accepted.
- **0.6.0:** **Space tab** (where your disk space goes: by source, kind and base model, the 20 biggest files,
  duplicates and Holding) and **Disk health re-check** (reads files again from the disk and flags **Changed on disk**
  when the bytes differ while the size and date did not; off by default, never changes a file). See the two sections
  above.
- **0.5.0:** **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**. **Quit** stops the app and everything it started; it asks first while a file action (move, copy, rename or delete) is running (a scan or hashing is simply redone next time).

  Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update.

  In tray mode a port taken by another program gives an error naming the port; with `--console` the app still moves to the next free port.
- **0.4.2:** Closing the app now waits until background hashing and the pickle check have really finished, so the
  index is always fully written and released when the app stops. Several tests that failed now and then are fixed.
- **0.4.1:** The check after a move to another drive now re-reads the copy from the disk on Windows too, not from
  the file cache, so it really proves the copy on disk is intact. It costs about 0.3 s more per GB.
- **0.4.0:** Fixes from an audit. A stricter pickle check (several ways to make a risky file look safe are closed;
  pickle files are checked again once). Safer holding folder: the auto-empty removes only the very files that were held,
  and Empty is off for entries whose move did not finish.

  Scan and hashing errors are shown; WSL file names that are not valid UTF-8 are skipped and reported instead of failing
  the folder. Civitai NSFW levels sent as text are understood and unknown levels are blurred. The picture list of a
  Trainer run with thousands of samples loads in under a quarter of a second instead of 6-8 s. A file and its link under
  a linked source folder count as one file.
- **0.3.0:** Trigger words with copy buttons; preview pictures (next to the model, from the Trainer run, or from
  Civitai when you turn that on); notes, tags and favourites that follow a file's content; a warning for `.ckpt`,
  `.pt`, `.pth` and `.bin` files that could run code; Rescan per folder and an optional automatic rescan; space freed
  and a search on the Holding tab; an action History; Export CSV.
- **0.2.2:** Faster, plus small fixes from the audit. A WSL rescan reads only the files that changed (a rescan with
  nothing changed went from 2.5-2.9 s to 0.3 s on a test folder of 174 files); a WSL file changed without any change to
  its size or date is only seen by a full scan of a new index.

  Emptying held files starts the WSL helper a fixed few times instead of three times per entry (10 entries: 31 starts
  before, 4 now; each start costs about 0.3-0.4 s). Big GGUF language models are read about 10 to 13 times faster.

  While files are hashed the page no longer rebuilds its filters, table and details every second (0.1 ms instead of up
  to 0.5 s per second at 5,000 files), so an open list stays open; a search runs once after you stop typing instead of
  on every key.

  New **Rebuild index** button in Settings (the rebuild happens at the next start). A hash now always belongs to the
  file that was read, even if a file was swapped in under the same name meanwhile; a half-made copy left by a failed
  move is removed only when it is really the copy the app made (also on Linux file systems that reuse file numbers); a
  folder that cannot be listed refuses the action instead of leaving side files behind.

  A source removed during a scan no longer comes back, a cancelled scan no longer counts as finished, `actions.log` no
  longer grows without limit, and a read-only `settings.json` no longer blocks **Use the backup**. Needs Python 3.11 or
  newer (3.10 was named before, but the app's web framework never installed on it).

- **0.2.1:** Safety fixes from an audit. A settings file that cannot be read no longer falls back to defaults: the app
  changes nothing and offers **Use the backup** or **Start with default settings**; a number of days it cannot read
  means "keep until emptied"; old deleted files are only removed automatically after a clean read of the settings.

  Starting the app twice opens the running copy and does nothing else. A damaged index is set aside and rebuilt instead
  of stopping the app. **Empty all** skips entries it cannot remove and names them. A finished hash is no longer lost
  while a scan writes, a file skipped once can be hashed again without a restart, and **Hash all** keeps to folders that
  are turned on. Civitai lookups wait when asked to slow down, and a run that stops says why.

- **0.2.0:** Rename, move and delete. Moves to another drive or between Windows and WSL copy, verify by SHA-256 and keep
  the original in a holding folder. Deleted files go to a private holding folder with Restore and Empty, and are removed
  for good after 30 days (adjustable).

  Side files travel with the model; nothing is ever overwritten; every action shows its plan first. Also fixes from an
  outside review of 0.1.1: a second detected folder with the same kind no longer replaces the first after a restart,
  settings that fail to save are not kept, and closing the app waits for a running scan.

- **0.1.1:** The WSL distro is chosen once at start (a change applies after a restart), so a running scan or hash
  can never mix two distros. A WSL that does not answer no longer leaves the app waiting forever, and a read that
  stops making progress is stopped and reported. Settings are saved more safely.
- **0.1.0:** First version. Scans Windows and WSL folders, reads model headers, hashes in the background, finds
  duplicates and damaged copies, looks files up on Civitai, names Hugging Face cache files and links LoRAs to their
  RulZ AI Trainer run. Read-only: rename, move and delete come next.

</details>
