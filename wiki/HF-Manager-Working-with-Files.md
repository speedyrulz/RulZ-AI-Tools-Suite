# Working with Files

Open a repo or bucket from [My Hub](HF-Manager-My-Hub) (or type its name in the box at the top) to see its files.

![A model's files with two selected](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/02-file-browser.png)

## Finding your way

Click folders to open them, filter and sort the list, and tick files to work on several at once.

<details>
<summary>More details</summary>

- Click a folder to open it; the path under the toolbar takes you back up (the house is the top level).
- **Filter…** narrows the list as you type; Enter [searches all folders](#search-all-folders). Click a column heading to sort.
- Tick files and folders to work on several at once. The bottom line shows how many and how big.
- **Xet** and **LFS** badges mark large files stored the Hub's way for big files.
- **Updated** shows when each file last changed; hover a date to see how long ago that was.
  - In a repo it is the date of the last commit that changed the file. The dates fill in a moment after the list
    appears, 500 at a time (for a folder of thousands of files, the first 3,000 get a date, in about 3 seconds since
    1.8.2).
  - The Hub keeps no record of when a file was first added, so repos have no "created" date per file; the header shows
    when the repo itself was created.
  - In a bucket, **Updated** is the file's own date from before the upload, and **Uploaded** is when it reached the
    bucket.
- The `hf://` path at the right copies the folder's address for the `hf` command line or Python.
- At the top: the type, the name (with a copy button), public or private, size and other details. Repos have a
  **Branch** picker; the star adds it to your favorites; **Open on HF** opens it on huggingface.co; the gear has
  Rename / transfer, Change visibility, Create branch, Duplicate and Delete (Create branch and Duplicate only for
  repos).

</details>

## Search all folders

Type in the filter box and press **Enter**, or click **Search all folders**. The matches from the open folder and
everything below it take the place of the file list, with their full paths.

<details>
<summary>More details</summary>

Since version 1.22.0, in repos and buckets.

- **What matches:** every word you type must be in the path. `*` and `?` work too, such as `*.safetensors`.
- **What you can do:** tick files, then **Download**, **Delete** or **Send to vast.ai**. Their folders are kept. Each row
  can also be previewed, renamed or opened in its folder. Move and Copy are not there, because they would put files of
  different folders into one.
- **Tick all** ticks what the filter box shows now, on all pages. Ticks that a later filter hides stay, but nothing
  happens to those files until you see them again.
- **Deleting:** a file that changed on the Hub since the search is left, and the app says so. From 50 files in a bucket, or
  501 in a repo, you type the number to confirm.
- **Limits:** a search stops after 200,000 files and shows the first 5,000 matches. The page says so when that happens;
  open a subfolder to search only that.
- **Back to the folder:** the X or **Esc**.

</details>

## Uploading

Upload files or folders from this computer (best for big files), drag and drop small ones, or
[push](#push-a-whole-folder) or [sync](#sync-a-folder-with-a-bucket) a whole folder.

- Before anything is uploaded you see the list, with files that already exist (and would be **replaced**) marked. A bucket
  keeps no earlier version of a replaced file.
- A model card from RulZ AI Trainer **replaces the repo's README**.

<details>
<summary>The ways to upload</summary>

**Upload** offers three ways:

- **Files or folders from this computer:** pick them in the app's own file browser. Best for big files: they're read
  straight from disk. Folders keep their structure. Jump to a place on the left (Home, Desktop, Downloads, your drives)
  or paste a path in the box at the top, tick files and folders, then click **Select**.

  A folder with more than 5,000 items shows 5,000 at a time; type in **Filter** to search the whole folder. `.git`,
  `__pycache__`, `.ipynb_checkpoints` and `.cache\huggingface` folders are left out. If a folder inside cannot be read,
  nothing is uploaded and the message names it (since 1.15.0).
- **Drag & drop files:** through the browser. Fine for small files.
- **Push a whole folder** (repos) or **Sync a folder** (buckets): see below.

**New folder** makes a folder to upload into; it appears on the Hub once something is in it.

Two picked files that would land on the same path (`a/model.bin` and `b/model.bin` picked on their own) are refused: pick
their folders instead. If the app could not check which files already exist, the list says so: files with the same name
are then overwritten (since 1.8.1).

</details>

<details>
<summary>Model cards from RulZ AI Trainer</summary>

Since 1.8.0: pick a run's `card` folder, a file in it, or the LoRA it was made from, and the app offers to upload it as a
model card.

- **What goes up:** exactly the files the card lists (`README.md`, the cleaned LoRA, the sample images), at the repo root
  rather than the open folder. Its `README.md` replaces the repo's README.
- **The confirm warns** about local paths, e-mail addresses or tokens in the README and about images that carry text, and
  Upload stays off until you tick **Upload anyway**.
- A public repo is named as public; when the app could not check whether the repo is public, it says that instead.
- The offer appears in model repos only, not in datasets, Spaces or buckets (both since 1.8.1).

**Helper files are left out.** `card.json` and `civitai.txt` are never uploaded, on every way of uploading (since 1.8.1):
picked files and folders, drag and drop, **Push a whole folder** and a bucket sync upwards. The upload list says how many
files were left out.

- A `card.json` counts as a helper file when its folder is named `card` or its content says it is a RulZ model card; a
  `civitai.txt` counts when such a `card.json` is next to it.
- Drag and drop passes no folder names, so there only a `card.json` that says so in its content is left out, together
  with a `civitai.txt` dropped with it.
- A `card.json` of your own in another folder is uploaded as usual.

</details>

## Downloading

Tick files or folders and click **Download (2)** (the number you ticked), or tick nothing and click
**Download all here** for everything in the current folder:

- **To my download folder** keeps the repo's folder structure there (`<folder>\models\<owner>\<name>\…`). When it's
  done, the Activity panel has an **Open folder** button.
- **Through the browser** saves one file, or a zip for several. If you left the page before it was ready, press **Save** on
  its card in the Activity panel; the file is kept for about 6 hours.

Each row also has its own buttons: preview (text and image files), rename, download to your download folder, and
delete.

On Windows, a file whose name Windows cannot store (ending in a dot or a space, or containing `< > : " | ? *`) stops the
download before anything is saved. The message names the first such file; download the other files by ticking them.

On Windows, `Lora.bin` and `lora.bin` are the same file. When a download, a copy through your computer or a bucket sync
would need both, nothing is downloaded and the app names the two (since 1.22.0).

<details>
<summary>How a download is checked</summary>

Since 1.8.2 a download **to my download folder** takes the list of files from the Hub at the moment it starts, and
checks afterwards that every file arrived with the right size. If any is missing it says how many, and names the
first, instead of "Saved to …".

</details>

<details>
<summary>The free-space check</summary>

Since 1.16.0 the app checks the free space before a download starts, and asks when it will not fit: **Cancel**, or
**Download anyway**.

- The question shows what is needed, what is free, and what is already there or still to come from other running
  downloads. A file that is there with the same size counts as already there, also if its content differs.
- A download through the browser needs room on the drive of your temporary folder (usually `C:`), about twice its size
  when it is zipped.
- **Run sync** down to this computer and **Copy to…** from a bucket to a repo are checked too.

</details>

## Rename, move, copy, delete

| Button | What it does |
| --- | --- |
| Rename | One item. Type `subfolder/new-name` to move it at the same time. |
| Move / Copy | Pick the destination folder in a folder picker (you can make a new folder there). Folders go with everything inside. |
| Copy to… | Into another repo or bucket: pick one of yours from the list or type its `owner/name`, then the destination folder (and branch, for a repo). Runs on the Hub whenever it can; bucket-to-repo copies pass through your computer. Asks first when files there would be overwritten (since 1.15.6). |
| Delete | Asks first. In a repo old versions stay in its history; in a bucket deleted files are gone. |

In a **repo**, every action is **one commit**. You can write the commit message, or tick **Open as a pull request
instead of committing directly** to propose the change instead. In a **bucket** changes apply at once.

## Preview and edit

Click a file name (or the eye button) to preview it: text files with colors for code, Markdown as a formatted page,
images as pictures.

- **Edit** changes a text file in place; **Save** asks for a commit message (or a pull request). In a bucket, **Save**
  writes the file at once.
- Closing the preview with text you typed and did not save asks first.
- If someone committed to the branch after you opened the file, the save is refused rather than overwriting their
  change: reopen the file and edit again.
- Markdown files over 200 KB are shown as plain text.
- A previewed README stays in its place: it cannot cover or restyle the app, or show a form (since 1.15.6).

Files over 5 MB can't be previewed: download them instead. Other file types (model weights, archives…) show their
size and a **Download** button.

![Previewing a README](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/03-preview.png)

## Look inside a safetensors file

Click a `.safetensors` file, or its eye button, to see what is in it without downloading it.

<details>
<summary>More details</summary>

Since version 1.21.0, in repos and buckets. Only the start of the file is read (up to 25 MB, mostly far less).

- **Precision:** how many parameters are stored as `BF16`, `F16`, `F32`..., and how much room they take.
- **Training info:** what the trainer saved in the file, such as the base model, the learning rate or the tags of a LoRA.
  **Show** opens a long value in full, the copy button copies it. Many files carry none.
- **Tensors:** name, type, shape and size. The first 1,000 are listed; type in the search box to find others.
- **Whole model:** for a model split over several files (`model-00001-of-00004.safetensors`), this adds up all parts. It is
  also a button on the model's `.safetensors.index.json`. When a part is missing, cannot be read, or does not match the
  index, the page says so and marks the totals.

</details>

## Branches and history (repos)

Switch branches with the **Branch** picker. The gear menu's **Create branch** starts one from the branch you're
on. The **History** tab lists the newest 200 commits; click an id to open it on huggingface.co.

## Sync a folder with a bucket

**Upload ▸ Sync a folder…** (or **Download ▸ Sync bucket folder to this computer…**) works like rsync:

1. Choose the direction, the local folder and the bucket folder. Optional: include or exclude patterns, separated
   by commas, such as `*.safetensors, *.json` or `logs/*`, and **Delete files at the destination that are not in
   the source** to mirror. The local folder must be a full path, such as `D:\models\run1` (since 1.8.1); going
   upwards it must exist.
2. Click **Preview changes** to see exactly what will be uploaded, downloaded or deleted, and how much.
3. Click **Run sync**.

> **Delete files at the destination** deletes for good: a bucket keeps no history. Since 1.15.6 the sync stops when a
> local folder cannot be read, instead of taking its files for deleted ones, and a sync down on Windows stops when a file
> name cannot be stored there.

## Push a whole folder

In a repo, **Upload ▸ Push a whole folder…** uploads a folder. Type or browse to its full path; the app always asks you to
confirm before anything is sent.

> With **Mirror** it also **deletes files on the Hub that are no longer in the folder**. The confirm names the deletion.

<details>
<summary>How a push works</summary>

- A big folder goes in several commits; a push that broke off continues where it stopped when you run it again.
- **Mirror** deletes in a last commit, once every upload has gone through, so a push that breaks off never leaves the
  repo with files deleted and the new ones missing.
- A pull request can be opened only on the `main` branch.
- The confirm (since 1.8.1) shows the folder, how many files it holds, their total size and where they go.
- An empty box, `.`, `..` or a bare drive letter is refused (before 1.8.1 these meant the app's own folder).
- A folder with nothing to send is not pushed, also with **Mirror** ticked: nothing is deleted then. To empty a repo
  folder, select its files and use **Delete**.

</details>

## The Activity panel

Uploads, downloads, moves and syncs run in the background, so you can keep working. The **Activity** button at the top
right opens the panel; it opens by itself when something starts.

- It shows progress, time taken, any error in plain words, and **Open folder** for finished downloads.
- **Clear finished** tidies it up.
- Up to three jobs run at once; the rest wait as *queued*. The number on the Activity button counts the running and
  queued ones.
- A **Windows notification** tells you when one failed, or finished after 30 seconds or more, also when every browser tab
  is closed (since 1.16.0).
- The PC does not go to sleep by itself while files transfer (since 1.16.0). Both can be turned off: see
  [Settings](HF-Manager-Settings-and-Troubleshooting).

### Cancel a transfer

Since 1.19.0 a job's card has a **Cancel** button:

| What | When you can cancel it |
| --- | --- |
| Download, upload, push a folder, copy to another repo or bucket, sync to a bucket | While it waits and while it runs |
| Move or rename, delete, copy inside a repo, sync to this computer | Only while it waits: stopping half way could leave things in a mess |
| A transfer on a vast.ai instance | On the vast.ai page |

- **A download** keeps the files that were already finished, and removes the half-downloaded ones. Download again to get
  the rest; files that are there already are skipped.
- **An upload** that is stopped before the Hub saves it leaves nothing there. Was it stopped while the Hub was saving, or
  between two parts of a big one, the card says that part of it may be there: look in the repo.
- Cancelling never deletes anything on the Hub.
- **Quit** from the tray icon asks first when a transfer runs, and then ends the transfers.

### Retry a transfer

Since 1.20.0 a transfer that failed, was cancelled or was cut off has a **Retry** button on its card. After a restart of the
app or the PC, what was still running or waiting shows as **Interrupted**. Nothing starts again by itself.

- **Downloads:** files that arrived are skipped; a half-finished file starts again. The free space is checked again.
- **Uploads, folder pushes, copies and syncs to a bucket** ask first, with a fresh look: how many files, which ones are there
  already and would be replaced, whether the place is public now, and what changed or is gone on your computer.
- **Pull requests:** when the first try may have opened one already, the question says so.
- **Your account:** a Retry runs only under the Hugging Face account the transfer ran with. Did you switch to another one,
  it stops and says so.
- **No Retry** for uploads and .zip downloads through the browser, a sync to this computer, a Mirror push, and a sync that
  deletes files. Start those again yourself.

The list keeps up to 100 transfers of the last 30 days. **Clear finished** also clears the cards with a Retry button.
