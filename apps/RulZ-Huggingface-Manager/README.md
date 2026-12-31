# RulZ Huggingface Manager

A friendly local web app for managing your Hugging Face **models, datasets, spaces and storage buckets**,
built with [NiceGUI](https://nicegui.io) and the official `huggingface_hub` library.

Moving, renaming, uploading and downloading files is much quicker than on the website or with the CLI:
select files in a table, click a button, done.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install
it is the suite's launcher. Guide: [the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/HF-Manager).

![My Hub in the dark look](docs/screenshots/01-my-hub.png)

## Quick start

### With the RulZ AI Tools Suite launcher

Open *RulZ Huggingface Manager* in the launcher and click **Install**. It installs Python if needed, makes a
Python environment in the app folder (`.venv`) and installs the app's packages. Then **Launch**: the app starts
with an icon in the notification area (system tray) and opens in your browser. Right-click the icon and choose
**Quit** to stop it. In the launcher, **Show console window** runs it in a console window instead.

### Windows

Double-click **`start-windows.bat`**.

The first run creates a virtual environment (`.venv`) and installs the dependencies. After that the app opens
in your browser at <http://localhost:8765>. You need Python 3.11 or newer
(<https://www.python.org/downloads/>, tick "Add python.exe to PATH" during install).

The app runs with an icon in the notification area (system tray) and no console window. Right-click the icon and
choose **Quit** to stop it.

<details>
<summary>The tray icon, the log and running in a console window</summary>

- Right-click the icon for **Open in browser**, **Open log** and **Quit**. Quit asks first while an upload, a download,
  a sync, a copy or a delete on the Hub is still running.
- The log is `logs\hf-manager.log`.
- To run it in a console window as before (closing the window stops it), start it with `start-windows.bat --console`
  (or set `RULZ_CONSOLE=1`).
- With `--host` (or `host` in `settings.json`) set to one network address of this computer, it runs in the console window by itself:
  the tray icon can only reach the app at this computer's own address or on the whole network.

</details>

### WSL / Ubuntu

```bash
cd "/mnt/c/path/to/RulZ-Huggingface-Manager"   # wherever the folder is
./start-linux.sh
```

The first run creates `.venv-linux` (kept separate from the Windows `.venv`, so the same folder works from
both Windows and WSL). Under WSL the app opens your **Windows** browser automatically.

If Ubuntu says the `venv` module is missing:

```bash
sudo apt update && sudo apt install -y python3 python3-venv
```

### Options

| Option | What it does |
| --- | --- |
| `--port 8765` | Use another port (also configurable in Settings) |
| `--host 0.0.0.0` | Listen on the network. **Not recommended: anyone who can reach it can use your token** |
| `--no-browser` | Don't open a browser window |
| `--console` | `start-windows.bat` only: run in a console window instead of the tray icon |
| `--version` | Print the version and exit |

Example: `start-windows.bat --port 9000` or `./start-linux.sh --no-browser`.

<details>
<summary>When the app already runs, or the port is taken</summary>

- Starting the app a second time just opens the already-running instance, also when that one runs on another port.
- If another program has the port and the app runs with the tray icon, it does not start and says so ("Port N is in use
  by another program." in an error box and in `logs\hf-manager.log`). Free the port or start it on another one.
- In a console window (`--console`) the app takes the next free port instead, and the console says which.
- An address that is not one of this computer's gives "Cannot listen on ...".

</details>

<details>
<summary>What each start checks</summary>

- The installed libraries must be the versions `requirements.txt` asks for; the start installs the right ones when they
  are not. Without internet it starts with the installed ones as long as they work.
- A Python environment that can no longer be used (its Python was removed or is too old, or its setup was cut short) is
  made again. Your settings are not kept in it.

</details>

## The new look (preview)

1.14.0 brings a preview of the new RulZ look. Click **Try the new UI** at the top right to switch, and
**Settings > Back to the old UI** to go back. Nothing else changes: the same pages, data and settings.

![My Hub in the new look](docs/screenshots/02-new-look.png)

<details>
<summary>What is different in the new look</summary>

- **A rail on the left** with the two places, **My Hub** and **vast.ai**, and Settings at its foot. A repo's page
  keeps My Hub marked.
- **Pinned**: your favourite repos (the first 12; My Hub shows them all), then up to five you opened recently, one click away.
- **The Activity card** shows what is running (one job, or how many) with its progress. Click it for the
  Activity panel; it no longer opens by itself. Esc closes it.
- **One disk meter**: the free space of the download folder's drive, read once a minute.
- **Open a repo or URL** sits in the rail (Ctrl+K).
- **My Hub** shows the totals under its title, and the types as chips with their counts.
- **A repo's page**: Rename, Move, Copy, Copy to and Delete show only while files are ticked, after "N ticked".
- **vast.ai** has three views, **Send**, **Command prompt** and **Connection**, with the attached instance in the
  header.
- **Page size** (75 to 110 %, 90 % at first) in Settings, kept per browser.
- Switching asks first if it would stop a command running in the command prompt.

</details>

The new look's icons are from [Lucide](https://lucide.dev) (ISC license, see `THIRD_PARTY_NOTICES.md`).

## First steps

1. Create a token at <https://huggingface.co/settings/tokens>. Pick **Write** access (or a fine-grained token
   with write permission on your repos), otherwise you can only browse and download.
2. In the app, open **Settings**, paste the token and click **Save & test**.
3. Pick a **download folder** (default: `Downloads/HuggingFace`; under WSL this is your Windows Downloads folder).
   Type its full path or use the folder button.

<details>
<summary>More about the token</summary>

- If you already ran `hf auth login`, the app uses that login automatically (or click
  **Import from "hf auth login" / HF_TOKEN** to save it).
- Recent `hf` versions log in through the browser with a *temporary* OAuth token that expires after a few weeks;
  Settings shows the expiry date. For a setup that keeps working, save a regular access token.
- Once saved, the token is never sent back to the browser: the box shows only its first and last characters
  (`hf_...abcd`). Paste a new token to replace it, or click **Remove saved token** (it asks first). The vast.ai key works the same way.

</details>

The token is stored only on your computer:

| Platform | Settings file |
| --- | --- |
| Windows | `%APPDATA%\RulZ-HF-Manager\settings.json` |
| WSL / Linux | `~/.config/rulz-hf-manager/settings.json` (permissions `600`) |

Windows and WSL keep separate settings, so add the token once in each. To keep the settings file somewhere else,
set `RULZ_HF_CONFIG_DIR` to a folder before starting the app.

## Features

### My Hub

Every model, dataset, space and bucket of your account in one table: create, rename, share, duplicate or delete them.

<details>
<summary>What My Hub does</summary>

- Every model, dataset, space and bucket in your account or organizations in one sortable, filterable table,
  with size, visibility and last update. Type any other username to browse their public repos.
- Storage totals per type.
- Create repos/buckets, rename or transfer them to an org, make them public/private, duplicate (the app says when
  the Hub is still copying large files), delete (delete asks you to type the name).
- **Actions**: tick several repos and download them, make them private or public, or delete them in one go. You see
  every repo that is meant before anything happens, a delete or **Make public** also asks you to type a confirmation,
  and at the end you see what became of each one.
- **Storage report** (in a repo's menu): how much space the large files of one of your repos take, and which of them no
  branch, tag or pull request uses any more. When any part of the check fails, there is no report instead of a wrong one.
  Not for buckets, which keep no old versions.
- **Delete old files for good** (in the storage report): tick files that nothing uses any more, and the app deletes them
  from the Hub. Everything is checked again right before, it stops at any difference, and afterwards it shows what is
  gone. The history is not rewritten: commit IDs stay, but an old commit's deleted files can never be downloaded again.
- Favorites and recently opened repos for one-click access.
- The search box at the top opens anything: `user/name`, a huggingface.co link (with or without `https://`), or
  an `hf://` path.

</details>

### Files in a repo or bucket

Browse folders, tick files and rename, move, copy, delete, preview or edit them. In a repo all changes go into one
commit (or a pull request); a bucket keeps no earlier version.

<details>
<summary>What the file browser does</summary>

- Folder navigation with breadcrumbs, multi-select, filter, sizes, LFS/Xet badges.
- **Search all folders**: press Enter in the filter box to search the open folder and everything below it (`*` and `?`
  work). Tick results and download, delete or send them to vast.ai with their folders kept.
- Dates: **Updated** for every file (in a repo: its last commit, filled in a moment after the list shows, for the
  first 3,000 items of a folder; the Hub keeps no date for when a file was first added), plus **Uploaded** in a bucket. The repo header shows when it was
  created. The file picker on this computer shows **Created** and **Modified**, the vast.ai folder browser the
  modification date.
- **Rename** (type `sub/new-name` to move at the same time), **Move** and **Copy** with a destination-folder picker.
  Folders are handled recursively.
  - In repos, all changes go into **one commit**. You can set the commit message or open a **pull request** instead.
  - In buckets, moves and copies run **server-side** (nothing is downloaded or re-uploaded).
- **Copy to...** another repo or bucket (server-side whenever the Hub supports it). It asks first when files there
  would be overwritten.
- **Delete** files and folders (one commit in repos).
- **Preview and edit** text files (README, JSON, YAML, Python...) with syntax highlighting, and preview images.
  Saving creates a commit (or PR). A previewed README stays in its place: it cannot cover or restyle the app, or show
  a form.
- **Look inside a `.safetensors` file**: click it, or its eye button, to see its precision, the number of parameters,
  its tensors and the training info saved in it (a LoRA's base model, learning rate, tags...). Only the start of the
  file is read, not the weights. For a model split over several files, **Whole model** adds them all up and says when a
  part is missing or could not be read.
- **New folder**: create (nested) folders, then upload into them.
- Repos: switch **branches**, create branches, see the **commit history** (the newest 200 commits).
- Copy the `hf://` path of any folder for use with the `hf` CLI or Python.

</details>

### Upload and download

Upload from this computer (best for big files) or by drag & drop; download to your download folder or through the
browser. Files that would be overwritten are flagged before you confirm.

<details>
<summary>How uploads and downloads work</summary>

- **Upload** files and whole folders straight from disk (best for big model files), or drag & drop in the browser.
  Files that would be overwritten are flagged before you confirm.
- **Download** a selection (or everything in the current folder) to your download folder, keeping the folder
  structure; or straight through the browser (several files are zipped). Afterwards every file is checked against
  the Hub's list (name and size): a download that left files out says so instead of "Saved". On Windows, names that
  Windows cannot store as they are (ending in a dot or a space, or containing `< > : " | ? *`) are refused before
  anything is downloaded.
- Before a download starts the app compares what is still missing with the free space on that drive (for a browser zip,
  a bucket sync to this computer or a copy from a bucket to a repo as well) and asks when it will not fit: **Cancel** or
  **Download anyway**.

</details>

### Push or sync a whole folder

Push a folder to a repo, or keep a folder and a bucket the same in either direction, after a preview.

> **Mirror** (push) and **Delete files at the destination** (sync) delete files that the source does not have. Files
> deleted from a bucket are gone.

<details>
<summary>How push and sync work</summary>

- Repos: **Push a whole folder** (a big folder goes in several commits; a push that broke off continues where it
  stopped), optionally mirroring: remote files that are gone locally are deleted in a last commit, once every upload has
  gone through. Type or browse to the folder's full path.

  Before anything is sent, the app always asks you to confirm, showing the folder, how many files it holds, their total
  size and where they go. A folder with nothing to send is not pushed, also with Mirror ticked (nothing is deleted
  then).
- Buckets: **Sync** a local folder up to the bucket, or a bucket folder down to your computer, rsync-style:
  preview exactly what will be uploaded/downloaded/deleted, then run it.
  Nothing is synced when a local folder cannot be read, or when Windows could not store a name.

</details>

### Send models to vast.ai

Attach your vast.ai instance and send it repos, folders or single files. The **instance downloads them itself**,
straight from Hugging Face at datacenter speed, and keeps going if you close the app.

<details>
<summary>Attach an instance and pick what to send</summary>

- Attach a vast.ai instance: the **vast.ai** page lists your instances (with the API key the `vastai` CLI already
  saved, or one you paste) and connects over ssh with one click. Without an API key, paste the ssh command from the
  instance's *Connect* button instead; any Linux machine you reach with ssh works the same way (with Python 3.10 or newer on it).
- Pick what to send from anywhere: tick repos on **My Hub** (yours, an organization's, or any user's), tick files
  and folders in any repo's file browser and press **To vast.ai**, paste huggingface.co links (repo, folder or single
  file), or search the Hub on the vast.ai page. Collect several into the **transfer list** and send them together.
- Choose where they go on the instance: type a path, browse the instance's folders, or click a suggestion (the
  instance's ComfyUI model folders, RulZ Trainer's models folder, `/workspace`, your recent destinations). Choose how:
  keep the repo's folders, files only (for ComfyUI's `loras`, `checkpoints`...), a folder named after the repo, or
  the Hugging Face cache (`HF_HOME`) for `from_pretrained()`. Optional filters (`*.safetensors`, skip `*.bin`...;
  letter case does not matter). The dialog shows the total size against the free space there.
- **A folder for each file**: under **Where each file goes** in that dialog, tick files and put them in `vae`, `loras`,
  `text_encoders` or a folder you type, below the one base folder. So one send can fill ComfyUI's whole `models` folder.
- **Setup kits**: do you send the same models to every new rental? Fill in the Send dialog once and press **Save as
  kit**. The kit keeps the repos, files, folder, layout and filters under a name; on the next instance, **Send** on its
  card fills the dialog in for you, and nothing goes until you press **Send** there.

  It always sends the newest files, except for a repo you picked at a fixed commit. What is no longer on the Hub is
  named, and you decide whether to send the rest. A kit is kept in the settings file on your computer, without any
  token.
- **Followed again after a restart**: the app remembers which transfers on the instance it was following, and takes them
  up again when it starts, so you still hear how they ended.

</details>

<details>
<summary>During the transfer</summary>

- The instance downloads the files itself: nothing passes through your computer. The transfer runs in the background on
  the instance and keeps going if you close the app or lose your connection.
- Progress shows in the Activity panel and under *Transfers on the instance*, with Cancel and Retry.
- Sending again skips files that are already there with the same size and the same checksum (the Hub's sha256 of the
  file, or its git blob id). A file of the same size whose content differs is downloaded again and replaced (before
  1.8.3 it was kept), and the transfer line counts every existing file it overwrote as replaced.
- Bucket files have no checksum the instance can check, so they are still compared by size only.

**With more than one instance or tab**

- A transfer goes to the instance the Send dialog shows. If another tab attaches a different instance while the dialog
  is open, Send refuses and nothing is sent.
- Cancel, Retry and removing a transfer likewise act only on the instance whose transfers the page shows.
- The page stays with the instance it shows: when another tab attaches a different one, its transfer list says so
  instead of switching, and the command prompt, Copy ssh command and Open terminal refuse until you reload the page or
  press Test.

</details>

<details>
<summary>When your Hugging Face token goes to the instance</summary>

- It goes only when a repo or bucket in the transfer is private or gated; for public ones it stays on your computer. The
  Send dialog says before you press Send whether it goes.
- When the app cannot check whether a repo is private, no token is sent: if that transfer then fails, **Retry with
  token** on its card sends it. Plain **Retry** sends the token only if the transfer's last start or retry did.
- The token travels over ssh, inside the transfer process's environment only (never on a command line or on the
  instance's disk).
- The first transfer installs `huggingface_hub` into `~/.rulz-hf` on the instance (about 30 MB); the instance's own
  Python environments are not touched.

</details>

### Save files from the instance

Before you end a rental, tick files and folders on the instance and save them to a model, dataset or bucket of yours.
The instance uploads them itself, also when you close the app. The app never ends an instance.

<details>
<summary>How saving works</summary>

- The card says **saved** only when every file was compared with its copy on the Hub.
- It lists what was **NOT saved**: links to folders, unfinished files, keys and logins, files with a Hugging Face token
  in them, and files that were made in the ticked folders meanwhile.
- A different file of the same name is replaced only when you tick **Replace**, and a public place asks for an extra tick
  each time.
- Your token goes to the instance for this (in memory only): set an **upload token** in Settings that can write to
  little, and that one goes instead.

</details>

### Command prompt on the instance

Run commands on the attached instance from the vast.ai page and watch their output. **Leaving the page or closing the
app ends the command**: start long jobs with `nohup` or in a terminal.

<details>
<summary>How the command prompt works</summary>

- Run shell commands on the attached instance (`nvidia-smi`, `ls`, `df -h`, `pip list`...) and watch their output as it
  comes, with progress bars shown as one live line.
- Commands run in bash with the instance's `/venv/main` Python on PATH; `cd` carries over to the next command (variables
  do not).
- ↑ / ↓ step through earlier commands. Enter while a command runs types an answer into it (a `y/n` question).
- **Stop** sends Ctrl+C and closes the connection.
- **Open terminal** opens a real ssh window on your computer logged in to the instance (vast.ai keeps that session in
  tmux).
- **Copy ssh command** copies the line to paste into your own terminal.

</details>

### Model cards from RulZ AI Trainer

Pick a trainer `card` folder for upload into a model repo and the app offers to upload it as a model card.

> The card's `README.md` **replaces the repo's README**.

<details>
<summary>What is uploaded, and what is left out</summary>

- **When it is offered**: you upload from this computer into a **model repo** and pick a trainer `card` folder, a LoRA
  `.safetensors` file next to its `card` folder, or any file inside it. Datasets, Spaces and buckets get no model-card
  offer; the files go up as usual.
- **What goes up**: exactly the files `card.json` lists (`README.md`, the LoRA, the sample images), from the card folder
  to the **repo root**, whichever folder you have open.
- The upload dialog says that the README is replaced, and warns when the repo is public (or when that could not be
  checked).
- Untick **Upload as model card** to upload the files you picked as usual.
- In model repos, a card whose `card.json` is damaged or lists files that are missing is refused with the reason.

The card's two helper files, `card.json` and `civitai.txt`, are never uploaded:

- They are left out of every upload from this computer (whatever you pick), of **Push a whole folder** and of bucket
  **Sync**. When you upload files, the upload dialog says how many were left out.
- A `card.json` counts as a helper file when its folder is named `card` or its content says it is a RulZ model card; a
  `civitai.txt` counts when such a `card.json` is in the same folder.
- Through the browser there are no folders, so only a `card.json` that is recognisable by its content is left out,
  together with a `civitai.txt` dropped with it.

</details>

### Activity, dark and light

- **Activity panel**: uploads, downloads and moves run in the background with progress; the panel lists every
  job with its result, errors in plain language, and an **Open folder** button for downloads. A file made for the
  browser that no tab has taken yet has a **Save** button; it is kept for about 6 hours.
- **Cancel a transfer**: downloads, uploads, folder pushes, copies to another repo or bucket, and syncs to a bucket have
  a **Cancel** button while they run. Each of them runs in a process of its own, so it really stops. Files that were
  already finished stay; half-downloaded ones are removed.

  When an upload was stopped while the Hub was saving it, the card says that part of it may be there. A move, a delete,
  a copy inside a repo or a sync to this computer can be cancelled only while it waits, because stopping half way could
  leave things in a mess. Quitting the app ends its transfers.
- **Retry a transfer**: a download, upload, folder push, copy or sync to a bucket that failed or was cancelled has a
  **Retry** button, also after a restart: what was cut off when the app or the PC stopped shows as **Interrupted**.
  Nothing restarts by itself.

  Files that arrived are skipped, a half-finished one starts again. Before anything is written to the Hub the app looks
  again and asks: which files would be replaced, whether the place is public now, and what changed on your computer
  meanwhile. A Retry never runs under another Hugging Face account.

  The list is kept in `transfers.json` next to the settings, without any token. No Retry for uploads or zips through the
  browser, or for anything that deletes files.
- **Windows notifications and no sleep**: with the tray icon, a Windows notification says when a transfer failed, or
  finished after 30 seconds or more, also with every browser tab closed. While files transfer, Windows does not go to
  sleep by itself (the screen may still turn off; a transfer that runs on a vast.ai instance does not keep this PC
  awake). Both are on, with a switch each in Settings. Not under WSL or Linux, and no notifications with `--console`.
- **Dark or light**: the RulZ look, black and red (the default) or white and red. The first start asks which one you
  want; switch any time with the sun / moon button at the top right or under Settings ▸ Appearance & behaviour.

## Notes

**Requirements**

| For | You need |
| --- | --- |
| The app | Python 3.11 or newer |
| Its libraries (installed at the first start) | `nicegui` 4.2 or newer (below 5), `huggingface_hub` 2.4 or newer (below 3); on Windows also `pystray` and `Pillow` for the tray icon |
| vast.ai | An `ssh` program (built into Windows 10/11 and Linux) and your ssh key in your vast.ai account; Python 3.10 or newer on the instance |

The app listens on `127.0.0.1` only by default, so only your own computer can reach it.

<details>
<summary>Opening the app under another name</summary>

- It answers only to this computer's own names (`localhost`, `127.0.0.1`, `[::1]`), so another website open in your
  browser cannot reach it through a name of its own pointed at your computer ("DNS rebinding").
- To open it under another name (a hosts-file alias, a reverse proxy), set `RULZ_HF_ALLOWED_HOSTS=name1,name2` before
  starting it (`*` turns the check off).

</details>

<details>
<summary>Files, paths and time limits</summary>

- Files you pick with "from this computer" are read directly from disk, so multi-GB uploads don't pass through
  the browser. Under WSL, Windows drives are under `/mnt/c`, `/mnt/d`...; you can also paste a Windows path
  like `C:\Users\me\model` and it is converted automatically.
- Downloads into the download folder include a small `.cache/huggingface` folder used by `huggingface_hub` to
  skip unchanged files next time.
- Temporary files (zips for browser downloads, sync plans) that an earlier run left behind, for example because the
  console window was closed, are removed when the app starts, once nothing in them has changed for three days.
- When the Hub stops answering, listings, history, dates and repo details give up: after 30 seconds for one request,
  at most about 3.5 minutes with the retries `huggingface_hub` makes.
- Uploads and commits keep waiting as long as they need, because a commit whose answer is slow may still have landed.

</details>

<details>
<summary>vast.ai keys and changed host keys</summary>

- The vast.ai API key and the attached instance are stored in the same settings file as the token.
- Each instance gets its own known-hosts file next to it (`ssh/`), because vast.ai reuses addresses for new rentals.
- If ssh reports a changed host key for an instance you restarted, rebuilt or rented anew, press **Test** on the attached
  instance, then **Forget this host's key**: that clears the instance's file (after a confirm). When it happens while
  attaching or connecting, the app asks right there, then connects again.
- A changed host key on an address the instance still uses stops the app until you forget the key: it does not switch to
  the instance's other route, and following a transfer stops too (the transfer keeps running on the instance).
- An instance that moved after a restart is still found at its new address.

</details>

## Project layout

<details>
<summary>Files and folders</summary>

```text
rulz_hf_manager/
  main.py            command line + server start
  config.py          settings file (token, download folder, preferences)
  hub.py             huggingface_hub wrapper: one file-system interface for repos and buckets
  vast.py            vast.ai: instances, ssh, planning a transfer, following it, command prompt
  remote_agent.py    the instance's side (standard library only, piped over ssh on every call)
  depcheck.py        checks the installed libraries against requirements.txt at the start
  kits.py            setup kits: saved Send dialogs
  places.py          a folder for each file of a send
  jobs.py            background jobs with progress and Cancel
  transfers.py       runs a transfer in a process of its own, so that it can be stopped
  transfer_child.py  that process
  unfinished.py      the list of unfinished transfers, for Retry after a restart
  bulk.py            one action on many repos: delete, make private or public, download
  storage.py         the storage report: large files that nothing uses any more
  purge.py           deletes such files for good, after checking everything again
  repo_guard.py      keeps uploads and that deletion apart
  search.py          searches a whole repo or bucket
  safetensors_info.py  what is inside a .safetensors file, from its header
  space.py           how much disk space a download still needs
  alerts.py          "a transfer ended" alerts, shown by the tray icon
  power.py           keeps Windows awake while files transfer
  platform_utils.py  Windows / WSL / Linux helpers
  hostcheck.py       refuses requests addressed to any name but this computer's (DNS rebinding)
  ui/                NiceGUI pages: dashboard, browser, vast.ai, settings, pickers, dialogs
  ui/theme.py        the RulZ look (colors, dark / light, "Choose your look")
  ui/new/            the new look (1.14.0 preview): frame (rail, Activity), style, Lucide icons
  ui/design/         the design guide's tokens.json
  static/            the RulZ logo (dark and light) and the browser-tab icon
rulz_tray.py         the tray icon on Windows (the same file in every RulZ app)
docs/                screenshots and the plan for the new look
assets/              app icon (.png, .ico) for shortcuts
tests/               pytest tests (no network, token or instance needed)
start-windows.bat    Windows launcher
start-linux.sh       Ubuntu / WSL launcher
```

</details>

## License

MIT (see `LICENSE`), except the RulZ name and logo: see `LOGO-NOTICE.md`. The new look's icons are Lucide's (ISC):
see `THIRD_PARTY_NOTICES.md`.
