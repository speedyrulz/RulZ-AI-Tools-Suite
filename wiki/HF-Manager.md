# RulZ Huggingface Manager

Manages your Hugging Face models, datasets, spaces and storage buckets from one page in your browser. Moving,
renaming, uploading and downloading files is much quicker than on the website or with the `hf` command line:
tick files in a table, click a button, done.

![My Hub: every repo and bucket in one table](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/hf-manager/screenshots/01-my-hub.png)

## What it does

- **My Hub:** every model, dataset, space and bucket in your account and your organizations in one table, with
  size, public or private, and last update. Storage totals per type. Type any other username to browse their
  public repos.
- **Manage repos:** create, rename or move to an organization, make public or private, duplicate, delete.
- **Files:** browse folders, then upload, download, rename, move, copy or delete files and whole folders. In a repo
  all changes go into **one commit** (or a pull request); in a bucket, moves and copies run on the Hub.
- **Big files:** uploads picked "from this computer" are read straight from disk, so multi-GB model files don't go
  through the browser.
- **Preview and edit** text files (README, JSON, YAML, Python…) and preview images. Saving makes a commit.
- **Bucket sync:** copy only what changed between a folder on your computer and a bucket, in either direction,
  after a preview of exactly what will happen.
- **Send to vast.ai:** pick models, single files or whole repos (yours or anyone's) and send them straight from
  Hugging Face to your vast.ai instance, into the folder you choose (ComfyUI model folders are one click). The
  instance downloads them itself at datacenter speed; nothing passes through your computer.
- **Command prompt for the instance:** run `nvidia-smi`, `ls`, `pip list` or any other command on the attached
  vast.ai instance from the vast.ai page and watch the output, or open a real ssh terminal with one click.
- **Activity panel:** uploads, downloads, moves and vast.ai transfers run in the background with progress.
- **Dark or light:** black and red, or white and red, like the other RulZ apps.

It runs on your own computer and only listens to your own computer by default (and only to its own names, so other
websites in your browser can't reach it). Your Hugging Face token is kept on your computer too.

## The new look (preview)

Version 1.14.0 brings a preview of the new RulZ look. Click **Try the new UI** at the top right to switch, and
**Settings > Back to the old UI** to go back at any time. The pages, your repos and your settings stay the same.

![My Hub in the new look](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulZ-Huggingface-Manager/docs/screenshots/02-new-look.png)

- A rail on the left with **My Hub** and **vast.ai**, your **pinned** repos (favourites, then up to five recent
  ones) and Settings at its foot.
- The **Activity card** shows what is running. Click it for the Activity panel, which no longer opens by itself;
  Esc closes it.
- A meter shows the free space where downloads go, and **Open a repo or URL** sits in the rail (Ctrl+K).
- My Hub shows its totals under the title and the types as chips with counts. In a repo, the actions for ticked
  files appear only while files are ticked. The vast.ai page has three views: Send, Command prompt and Connection.
- **Page size** (75 to 110 %) is in Settings and kept per browser.

## Start here

| If you want to… | Read |
| --- | --- |
| Install it, add your token and open your repos | [Getting Started](HF-Manager-Getting-Started) |
| See all your repos, create, rename or delete them | [My Hub](HF-Manager-My-Hub) |
| Upload, download, move, copy, rename or edit files | [Working with Files](HF-Manager-Working-with-Files) |
| Send models and repos to a vast.ai instance | [Sending to vast.ai](HF-Manager-Sending-to-vast.ai) |
| Change settings, or fix a problem | [Settings and Troubleshooting](HF-Manager-Settings-and-Troubleshooting) |

## Requirements

- Windows 10 or 11 (it also runs under WSL / Ubuntu, see [Getting Started](HF-Manager-Getting-Started#wsl--ubuntu)).
- Python 3.10 or newer. The launcher installs it for you if it's missing.
- A Hugging Face account and an access token with **Write** permission to change things. Without a token you can
  still browse public repos.
- No graphics card needed.

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Huggingface-Manager>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Huggingface-Manager/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Huggingface-Manager/LOGO-NOTICE.md)).

## What's new

| Version | Highlights |
| --- | --- |
| **1.15.4** | **Less memory.** The list of a very big repo or bucket takes about a third of the memory it took: 42 MB instead of 123 MB for 100,000 files. A Mirror push lets go of that list before it uploads. Small files you download go straight to disk instead of through memory. READMEs you looked at are no longer kept by the hundred, and opening one no longer makes the page wait while it is converted. The vast.ai command prompt keeps only the lines it can show, however much a command prints. On the instance, following a transfer of very many files no longer reads the whole file list again every time. |
| **1.15.3** | **Faster everywhere.** The app starts in about half the time once a start has passed, and My Hub is asked for while the browser still opens. Moving, copying and downloading many small files (captions, configs) takes a fraction of the time: 200 of them moved in 2 seconds instead of 11 on our test Hub. Ticking, sorting and filtering no longer send the whole list to the browser again, which you notice in folders with thousands of files. My Hub shows your last list at once while it asks for news. Previews, .zip downloads, opening a repo by its name and, on vast.ai, Attach, Test and transfers of many small files are quicker too. |
| **1.15.2** | **Quit really ends everything.** Quit in the tray icon menu now also ends a program that the app started while it was shutting down. Before, such a program could stay running after the app was gone. |
| **1.15.1** | **Less repeated work.** Copying many ticked repo files to a bucket goes in one batch instead of about four requests per file. A .zip download through the browser takes about half the temporary space, and is cleaned up while the app just keeps running. My Hub asks for models, datasets, spaces and buckets at the same time when it lists someone else's account. The Filter boxes wait for a short pause in your typing, so big folders stay quick. While a vast.ai transfer is being followed, the page reads the transfer list from the instance every 30 seconds instead of every 5; the progress still moves on. The Activity list is only built when you open it. |
| **1.15.0** | **50 fixes from an audit.** Moving or renaming a bucket file uses the content it has now, so a file a training run saved meanwhile is never replaced by its old version. A push or upload stops and says so when a local folder cannot be read (a Mirror push used to delete its files from the repo). Pasted links work with spaces (`%20`), bucket folders, `/raw/` links, pull request branches and `user/name@branch`. A save that fails after you closed the preview is reported, two dropped files with one name are never mixed, and History shows your last change. vast.ai: the Send dialog can be closed while it sends, several repos go to the Hugging Face cache in one transfer, that layout starts at the instance's `HF_HOME`, the command prompt shows lines with Windows line endings, and Retry no longer counts leftovers as progress. A second start behind an HTTP proxy opens the running copy instead of starting another one. |
| **1.14.1** | **Starts behind a proxy again.** On a PC with an HTTP proxy set, the tray icon asked the proxy about this PC, took a free port for a taken one and did not start the app. It now asks this PC directly. A program on the port that is not a web server no longer stops the tray icon with an error. |
| **1.14.0** | **Try the new UI.** A preview of the new RulZ look: a rail with My Hub, vast.ai and your pinned repos, an Activity card that shows what is running, a disk meter, the open box in the rail (Ctrl+K), type chips with counts, view tabs on the vast.ai page and a page size setting. **Try the new UI** at the top right switches; **Settings > Back to the old UI** goes back. See [The new look](#the-new-look-preview). |
| **1.13.0** | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself. Started the usual way, nothing changes. |
| **1.12.1** | **Stop and Quit always close the tray icon.** If the icon's right-click menu was open while the app was stopping, the app ended but its tray icon stayed, the launcher kept saying it was still running, and every later Stop was ignored. The tray now closes its menu and then itself. |
| **1.12.0** | The launcher (1.39.0 or newer) can stop this app: **Stop** on its page in the launcher asks the tray icon to quit. If a job is running, or the app does not say whether one is, the tray asks first on its own Yes/No box (**No** keeps it running). **Quit** on the tray icon now also asks when it cannot tell whether a job is running. |
| **1.11.0** | **Quit stops the app properly.** Tray **Quit** now asks the app to shut down on its own first and waits for it (up to 10 seconds) before it falls back to ending it by force, so the app can close its connections and clean up. Then it ends anything the app started that is still running. |
| **1.10.0** | **Tray icon instead of a console window.** The app now runs with an icon in the system tray (notification area) instead of a console window on the taskbar. Right-click the icon for **Open in browser**, **Open log** and **Quit**; Quit asks first while an upload, a download, a sync, a copy or a delete on the Hub is running, then stops the app and everything it started. Starting it a second time opens the browser instead of a second copy. Output goes to a log file in the app's `logs` folder. The launcher's **Show console window** switch (or `--console`) brings the console back. An install made before this version keeps the console until its next update. In tray mode a port taken by another program gives an error naming the port; with `--console` the app still moves to the next free port. |
| **1.9.1** | **Lighter on the instance and the browser.** With the vast.ai page open in several tabs, the automatic refresh of the transfer list now asks the instance once for all of them; the refresh button and every action still ask it afresh. The local file picker sends a folder with more than 5,000 items 5,000 at a time and says so: type in Filter to search the whole folder (names and dates), and sorting by a column picks from the whole folder. The first-start look chooser is removed when it closes. |
| **1.9.0** | **Fixes and speed-ups from an audit.** A mirror push deletes a file on the Hub only if it is still exactly as it was when the plan was made, so a file someone changed meanwhile is kept. Downloading a few files from a big repo no longer lists the whole repo first (seconds faster) and fetches up to 8 files at once. File dates fill in with far less page traffic, and select-all works on very large tables. On a vast.ai instance, two tabs can no longer start the same transfer twice, Forget and Retry cannot run over each other, and a branch transfer is pinned to the commit its file list came from. Dialogs are removed when closed instead of piling up, and double clicks on Rename, Move, Copy, Delete, Save, Attach, Test and Connect run once. |
| **1.8.6** | **Small vast.ai fixes.** The Send dialog reads the attached instance afresh when it opens, so its free space and running-transfer count are current. A followed transfer's card moves on every couple of seconds instead of waiting for the next list refresh. After a Retry, "replaced" counts the whole transfer, not only the retry. When an instance moved after a restart and its new address does not answer yet, the app says so and asks you to try Test again in a minute, instead of offering to forget the key of its old address. |
| **1.8.5** | **Host-key messages always name a button that is there.** The host-key message now says to press **Test** first (the **Forget this host's key** button shows once the card has the error). When the changed key is on another route or another instance than the attached card, the message says to Detach and Attach that instance again instead of naming a button that is not shown. A late reconnect from another browser tab can no longer overwrite a newer attached address or undo a Detach. |
| **1.8.4** | **A changed host key stops the connection.** When an instance answers with a different ssh host key than last time on an address it still uses, the app now stops and shows the host-key message with **Forget this host's key**, also while attaching and while following a transfer (the transfer itself keeps running on the instance). Before, it quietly switched to the instance's other route (direct or vast.ai's proxy) and carried on. An instance that moved to a new address after a restart is still found there as before. See [Sending to vast.ai](HF-Manager-Sending-to-vast.ai#troubleshooting). |
| **1.8.3** | **vast.ai fixes.** The instance list works again: vast.ai retired the list the app used (it answered `410 Gone`), so attaching from the list and reconnecting after an instance restart failed; the app now reads the new list page by page and refuses a list that may be incomplete rather than hide an instance. Every action goes to the instance it was opened for: Send to the one the dialog shows, Cancel, Retry and remove to the one whose transfers the page shows, and a page no longer switches when another tab attaches a different instance (it says so instead). Your Hugging Face token goes to the instance only when a repo or bucket in the transfer is private or gated; the Send dialog says whether it goes, and a failed transfer that ran without it offers **Retry with token**. "Already there" now means the same size **and** the same checksum, so a damaged or changed file is downloaded again and counted as replaced. A transfer whose instance restarted shows as stopped instead of running forever. A changed host key gets a plain message and a **Forget this host's key** button; a refused ssh key no longer causes useless reconnects. A full instance disk stops the transfer with "The instance's disk is full". Bucket links to one file are read as a file, filters ignore letter case, and the Send dialog's example line follows the folder box. See [Sending to vast.ai](HF-Manager-Sending-to-vast.ai). |
| **1.8.2** | **Downloads, time limits and faster dates.** A download is checked afterwards against the Hub's list of files (name and size); before, a failed download into a folder that already held files could still say "Saved to …". On Windows, file names that Windows cannot store (ending in a dot or a space, or with `< > : " \| ? *`) are refused before anything downloads. Listings, history, dates and repo details stop waiting after 30 seconds per request (at most about 3.5 minutes with retries) instead of hanging on a silent Hub; uploads and commits still wait as long as they need. The **Updated** dates fill in about eight times faster (3,000 files: 25 s → 3 s). A push counts its files much faster when the folder has a `.git` folder (30,000 files under `.git`: 15 s → 0.02 s). Links typed without `https://` open the right repo. **Duplicate** says when the Hub is still copying the large files. A second start finds the running app on any of the next 30 ports. Each start checks the installed library versions and installs the right ones when they are outside the app's bounds. Saving settings retries when another program briefly holds the file. See [Working with files](HF-Manager-Working-with-Files#downloading). |
| **1.8.1** | **Upload safety fixes from an audit.** **Push a whole folder** with an empty folder box, `.`, `..` or a bare drive letter used to push the app's own folder, and with **Mirror** it deleted the repo files that were not in it; the box now needs the full path of an existing folder. Every push asks you to confirm first, showing the folder, the number of files, their size and where they go. A folder with nothing to send is not pushed, also with Mirror. Bucket **Sync** needs a full path for the local folder too. A model card's helper files, `card.json` and `civitai.txt`, are now left out on every way of uploading (picked files, drag and drop, a pushed folder, a bucket sync upwards), and the upload dialog says how many were left out. The model-card offer appears in model repos only. The model-card confirm also warns when the app could not check whether the repo is public, and every upload confirm says so when it could not check which files already exist. The model card check flags server folder paths such as `/workspace/` and a sample image that is not a real PNG. See [Working with files](HF-Manager-Working-with-Files#uploading). |
| **1.8.0** | **Upload a model card from RulZ AI Trainer.** Picking a run's `card` folder (or its LoRA) offers to upload it as a model card: the files the card lists, at the repo root, never `card.json` or `civitai.txt`. The confirm warns about paths, e-mails, tokens and image text and names a public repo. See [Working with files](HF-Manager-Working-with-Files#uploading). |
| **1.7.1** | **The rest of the audit fixes.** Saving an edited file no longer overwrites a commit someone made after you opened it: the save is refused and you are asked to reopen the file. A double click opens one preview or one download, and **Copy to…** opens one dialog. The History tab tries again after a failed load. Bucket downloads stop with an error when a file was deleted after the list was read, instead of leaving it out. On the vast.ai page, an older search or transfer list no longer replaces a newer one, and removing an item from the transfer list works with two tabs open. The Activity panel and the transfer list update in place instead of being redrawn every moment, so a click on Cancel or Follow is no longer lost. Large JSON previews no longer stall the app. On the instance, a stuck install stops after 15 minutes, a newer required huggingface_hub is installed when needed, and a rejected token is not retried. |
| **1.7.0** | **Fixes from an audit.** Transfers followed on a vast.ai instance no longer hold up local uploads and downloads. One click on Send can no longer start the same transfer twice, and the clash check now tells revisions and repo types apart. The folder pickers no longer choose a different folder from the one shown, and the instance picker's Hidden switch works again. A damaged settings file is always kept as a backup before it is saved over. A bucket sync preview is thrown away when its settings change. Large Markdown previews no longer freeze the app. Temporary download folders are cleaned up. |
| **1.6.2** | **Files can be selected in the file picker.** In the window for choosing files and folders on your computer, files could not be selected, neither by ticking their box nor by clicking their name (folders could). Both work now, and files show a file icon instead of a blank space. In a repo's file list, files of unrecognised types (such as LICENSE or .bat) could not be ticked either; fixed as well. |

<details>
<summary>Older versions</summary>

| Version | Highlights |
| --- | --- |
| **1.6.1** | **The file picker scrolls again.** In the window for choosing files and folders on your computer (Upload, Sync, and the other folder pickers), a long folder showed only its first screen and could not be scrolled. The list now scrolls inside the window. |
| **1.6.0** | **New look and icon.** The same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, a drive with a download arrow. |
| **1.5.0** | **File dates.** The file list has an **Updated** column: in a repo the date of the last commit that changed each file (filled in a moment after the list appears), in a bucket the file's own date plus when it was **Uploaded**. The repo header shows when the repo was created. The file picker on your computer shows **Created** and **Modified**, and the vast.ai folder browser shows when each file and folder last changed. |
| **1.4.0** | **Audit fixes and speed-ups.** Space pages work again (they showed "Hub error 400"). A second **Copy to…** of a folder into a bucket no longer nests it. A download no longer reports success when the Hub can't be reached, and a single file downloads without listing the whole repo. **Mirror** push deletes last, after every upload (and inside the pull request when you asked for one). My Hub refreshes after rename / visibility / delete. The editor keeps a file's encoding and line endings. `hf://` paths and links to a branch open the right folder and branch. vast.ai transfers: two repos with the same file name no longer share a temporary file, an empty file no longer keeps an old one, Cancel and Retry are safe, and the command prompt shows questions and accented text correctly. Safer: the app answers only to `localhost` / `127.0.0.1` (see [Settings ▸ Troubleshooting](HF-Manager-Settings-and-Troubleshooting#troubleshooting)), and saved keys are never sent back to the browser. Faster: the Activity panel, commit history, browser zips and the file picker. |
| **1.3.0** | **Command prompt** for the attached vast.ai instance: run commands and watch their output (folder carries over, history on ↑ / ↓, live progress line, answer questions, Stop sends Ctrl+C), plus **Open terminal** for a real ssh window and **Copy ssh command**. See [Sending to vast.ai](HF-Manager-Sending-to-vast.ai#command-prompt). |
| **1.2.0** | **Send to vast.ai:** attach a vast.ai instance (with your vastai CLI key, a pasted key, or an ssh command), tick repos on My Hub or files in any repo, paste links or search the Hub, and send them straight from Hugging Face to a folder you choose on the instance. Suggests the instance's ComfyUI model folders, can drop the folders or fill the Hugging Face cache, filters by pattern, checks free space; transfers run on the instance with progress, cancel and retry. |
| **1.1.0** | First version in the RulZ AI Tools Suite. The RulZ look: black and red or white and red, the RulZ logo, a **Choose your look** question on first start and a sun / moon button to switch. Installs and updates from the launcher. |

</details>
