<p align="center">
  <img src="src/renderer/src/assets/logo.png" alt="RulZ" width="420">
</p>

# RulZ AI Tools Suite

One Windows launcher for all the RulZ apps. Browse every app with its screenshots and guide, install it with one
click, keep it up to date and start it, all from one window.

| Dark (default) | Light |
| --- | --- |
| ![The launcher's home page in dark mode](docs/screenshots/home-dark.png) | ![The launcher's home page in light mode](docs/screenshots/home-light.png) |

## Install

1. Download `RulZ-AI-Tools-Suite-Setup-<version>.exe` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases/latest) and run it.
2. Click an app and press **Install**. If it needs Python, Git, FFmpeg or another program, the launcher installs it
   first or shows you how.

The launcher keeps itself and your apps up to date. How to use it, and a guide for every app, are in the
**[wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki)**.

The home page lists the apps as cards, as small tiles (a click on a tile starts an installed app) or as rows. The installed
apps can be sorted by your own order, by name or by Recently used, which counts the starts made through the launcher; a
start from a desktop or Start menu shortcut is not counted. Settings has a button that clears that history.

The **Updates** chip lists the apps that have an update, one row each: the version you have and the new one, when it
came out and how big it is, and one line from the notes of each release in between (newest first, up to five), with
**Full notes** to read the rest on GitHub. Apps installed from git show **New commits** instead, which opens the list
of changes since your copy. **Update** and **Update all** work as before.

On the page of an app the launcher installed, **Other versions** lists its 10 newest releases with their dates and the first
line of their notes, and **Install this version** puts one in place of the one you have (older or newer; settings saved by a
newer version may not load in an older one). Any release but the newest turns **Hold** on: a held app is left out of the
Updates chip, the tray count and Update all, shows **Held** on its tile, and its page says what is available until you
press **Release hold**. **Hold at this version** does the same for the version you have now. Apps installed from source
can go back to a release that has a source tag (`<app>-src-v<version>`, made by the repository's App branches workflow).

| Tiles | List |
| --- | --- |
| ![The home page as tiles, with 16 apps installed](docs/screenshots/home-tiles.png) | ![The home page as a list](docs/screenshots/home-list.png) |

Until you install your first app, the home page shows a **Start here** panel with three ways into the suite: train a
LoRA, chat with a local model, or work with ComfyUI. Each one is a short row of apps in the order you would use them,
and a click on an app opens its page. An app's page has a **Works with** box that lists the other apps it is used
together with, with one line on what each does there and whether it is installed. When an app cannot work without
another one (RulZ Coding Agent needs RulZ LLM Suite), the box marks that app as **Needed**, and the install dialog
says so if it is not installed yet. The launcher never installs a second app for you.

| Start here | Works with |
| --- | --- |
| ![The home page before anything is installed, with the Start here panel](docs/screenshots/home-start-here.png) | ![RulZ Coding Agent's page, with RulZ LLM Suite marked as needed in the Works with box](docs/screenshots/app-works-with.png) |

Pin the launcher to the taskbar and right-click its icon to start an app without opening the launcher: the list shows
**Recently used** (up to 5 apps) and **My apps** (the next 7 in your own order). If the launcher is closed, it starts
the app and closes again without showing a window; if it is open, it starts the app and stays as it is. When an app
can't start (it was uninstalled, its setup didn't finish or its files are missing), the launcher opens on that app's
page and says why. Starts from this list count as Recently used. An app you remove from the list in Windows stays off
it until you clear that history in Settings.

Three settings, all off at first, keep the launcher close at hand:

- **Keep the launcher in the tray**: closing the window keeps the launcher running next to the clock (about 200 MB
  of memory). Its menu has the same Recently used and My apps as the taskbar list, plus Open launcher, Check for
  updates and Quit; the tooltip says how many updates there are, and it looks for them every 6 hours (when the update check at start is on). Quit asks
  first while something is being installed. "Close the launcher when an app is opened" then hides it instead.
- **Start with Windows** (with the tray on): the launcher starts in the tray when you sign in.
- **Quick-launch shortcut**: press a key combination (Ctrl+Alt+Space is suggested) from any program to open a small
  search box. Type, then press Enter to start the app; Esc closes the box. If another program already uses the
  combination, Settings says so.

**Finished jobs.** When a long job ends in RulZ AI Trainer, Music Trainer, LLM Trainer, Training Captioner, RulZ Studio
or Model Merger, the app leaves a small note and the launcher shows a Windows notification (several jobs that end
together make one). The bell in the top bar lists the jobs of the last 7 days with their result, counts, where they
ran and how long they took; click one to open its app, and **Clear** empties the list. A note holds only the job's name,
its result and counts, never an error, a path or a prompt. In Settings, **Notify me when a job ends** turns it off,
each app has its own switch, and **Send a test notification** checks that Windows shows it. Notifications need the
launcher to be running: keep it in the tray to get them with its window closed.

**Send to.** An app can hand its pictures, a dataset folder or a LoRA to the next one: Image Crawler, Image Organizer and
Image Tournament to Image Preparer, Image Preparer to Training Captioner, Training Captioner to RulZ AI Trainer, and RulZ
AI Trainer to RulZ Studio. The **Send to** button starts the launcher if it is not running; the launcher always asks
first, naming both apps and what would be opened, and then opens it there. Nothing is moved, copied or changed. Both apps
need a version with Send to; the launcher says so when the receiving one has to be updated.

An app that runs from its install folder shows a green **Running** dot on its card, row, tile and page, whoever started
it. The launcher looks again every 10 seconds while its window is showing (not while it is hidden, minimized or in the
tray); one look covers every app, because listing a PC's programs takes a few seconds on a busy machine. An app the
launcher installed is recognised by its folder (which must lie at least two levels below a drive, such as `D:\Apps\X`);
one you added by hand only by its own program file (an .exe) and what that started inside its folder. The launcher's
own programs never count.

A running app has a **Stop** button, also in a tile's "..." menu, and it always asks first. A browser app (RulZ AI
Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Hugging Face Manager, Image Crawler) is stopped
through its own tray icon: the launcher asks the tray to quit, as **Quit** on the icon does, and ends no program of it
itself. This needs a version of the app whose tray takes that request; with an older one the launcher says to update the
app or use Quit on its tray icon, and an app started without its tray (with its console) cannot be stopped from here.
The question says whether a job is running, as the app's status page tells; either way the tray decides: when a job
is running, or it can't tell, it asks you on its own Yes/No box before it ends the job, and No keeps the app running.
The launcher waits up to a minute for the tray to quit; if it is still there, it says the app is still stopping or
waiting for your answer on its tray icon, and offers **Check again**. Any other app is asked to
close like its window's close button does (its own "are you sure" questions may appear). An app that is its own .exe
is asked through that program; if the launcher installed it and it is still open after 10 seconds in all, or has no
window to ask, **Force stop** is offered, with a stronger warning for apps that run long jobs, and ends only the
programs of that same .exe, never what they started. An app started through Python or a batch file (Training
Captioner, Image Preparer and others) is asked only through its programs that own a window, and has no Force stop: if
it does not close, close it yourself. Every program is asked or ended by its identity (id, program file and start
time, checked on the process itself, never `taskkill`), and only if its real file lies inside the app's real folder
(links followed). A folder that another install shares, or that holds another install, is not guessed at: two apps in
one folder cannot be stopped, and what runs under a nested install is never given to the outer app. A Stop goes ahead
only on a question answered in the last two minutes; if what runs changed, the launcher asks again. If the launcher
cannot check afterwards whether the app closed, it says so, keeps the app shown as Running and offers **Check again**.
A program that cannot be checked or that resolves outside the folder is left alone and keeps the app from counting as
stopped; if the app starts again while it is being stopped, the launcher says "started again" and asks anew before
touching the new programs. Other programs of the folder are not ended, and the answer names them as "left running".

A browser app also gets **Open in browser** when its tray is running and its status page answers. The launcher looks
for the tray on the port of its `--port` argument, then on the app's saved port setting, then on the default, and opens
only `http://127.0.0.1:<port>/`. Both checks are made again at the moment of opening.

The **GPU** button in the top bar shows each NVIDIA card's memory in use and load (from `nvidia-smi`, every 5 seconds
while the panel is open) and which of the suite's GPU apps are running. Windows does not give a memory figure per app.
On the page of a GPU app (trainers, LLM Suite, Training Captioner, Image Crawler, ComfyUI Launcher, Model Merger), a
line under the buttons says when a card is more than half full and which apps are running; it never stops a start.

The **Maintenance** button (the stethoscope) in the top bar opens a page with four parts:

- **Check all apps** looks at every installed app, three at a time, and starts none of them. Each row lists what passed
  and what did not, each with an icon and a word: the install folder and program file are there, setup finished, the
  Python environment's `python.exe` runs, the installed PyTorch's CUDA is not newer than your NVIDIA driver's (read from
  the package's `METADATA` and the header of `nvidia-smi`, never by importing torch), `onnxruntime` and `onnxruntime-gpu`
  are not both installed, WSL has `Ubuntu-24.04` for the ComfyUI apps (it only lists the distros), and the install drive
  has room (a warning below 20 GB, a problem below 5 GB). When setup is unfinished or an environment's Python does not
  run, the row has a **Repair** button, the same one as on the app's page; nothing else is fixed for you. **Copy report**
  puts the rows on the clipboard as text, with your home folder written as `%USERPROFILE%`.
- **Disk use** measures each installed app (program, Python environment, models, outputs, other) and the shared Hugging
  Face, pip and PyTorch caches. It walks the folders in the background with a **Cancel** button, never follows links
  or junctions, and keeps the sizes with the time they were measured until you measure again. Model files are not
  deleted here: Model Library's delete checks what uses them.
- **Clean up** sends only two kinds of folder to the Recycle Bin, after a question that lists each one with its size and
  has Cancel selected: the `.rulz-new` folder the launcher leaves next to an app it installed (a half-unpacked update),
  and the pip cache. Nothing moves while any install, update or repair runs, and none can start while the folders are
  being moved. The question's list is the list that is moved: a folder that changed since, or a list older than 10
  minutes, is left alone, and so is a folder that is a link, lies behind one, or is or holds an installed app. The
  folders go to the Recycle Bin when their drive has one; if it is off or the folder is too big for it, Windows
  deletes them for good. A `.rulz-old` folder (the previous version kept during an update) is only listed, with an
  **Open folder** button: it can be the only copy of the app or hold its old models, so you check it and delete it
  yourself.
- **Settings backup** saves the settings of your installed apps in one file, and puts them back on this PC or another
  one. Keys, tokens, commands and extra arguments are never in the file, and neither are models, outputs, chats, photo
  libraries or run histories. **Restore...** lists each app with the number of settings that change. Settings that belong
  to one PC (ports, graphics cards, program folders), addresses outside the PC, and switches that let an app act by itself
  are listed one by one with the value now and the value in the backup, and only the ones you tick are restored. Nothing
  else in an app's settings is touched. An app must be closed, and some must have been started once so that their settings
  exist. **Undo** takes the last restore back; a setting you changed since stays as you have it. What is and is not
  saved: [docs/settings-backup.md](docs/settings-backup.md).

| The restore list |
| --- |
| ![The restore list: settings that need a tick are shown with their value now and the value from the backup](docs/screenshots/settings-restore.png) |

The **Rentals** button (the cloud with a cog) in the top bar opens a page that lists every instance on the vast.ai
account of the key saved in Settings, Keys. Apps with their own key may use another account, so the page never says
that nothing is rented. Each instance shows its GPU, its status (an icon and a word), its id and label, which RulZ app's
label it carries (or that it has none), the price per hour, the running time, the cost as "up to about" (time spent
stopped bills only the disk, and data traffic is extra), the GPU use, and whether its machine is a favorite or ignored.
The header adds up what the running instances cost per hour; the disks of stopped instances, which still bill, are
shown apart. A stopped instance says so, and an instance whose GPU stayed under 5% for 30 minutes is marked as possibly
idle, because it may also be downloading or uploading. **Ignore machine** puts the instance's machine on the shared
ignored list (**Stop ignoring** takes it off); it does not stop the instance. **Destroy…** asks first: the question
reads the instance again from vast.ai, says that everything on it is deleted and cannot be brought back, and has Cancel
selected, so Enter never destroys. An instance that no RulZ app labelled needs a tick box, "I know what this instance
is". Nothing is ever destroyed automatically, and a Destroy is sent only once: if the answer is unclear, you check
vast.ai yourself. How the last Destroy ended stays on the page until you dismiss it, and quitting the launcher while one
runs asks first. **Settings** has a **Warn about idle rentals** switch (on by default, and usable while the launcher
stays in the tray): it checks vast.ai every 5 minutes and shows a Windows notification when a rented GPU was under 5%
for 30 minutes. It only warns.

The launcher asks GitHub for updates, READMEs and its own new versions. Without a token GitHub allows 60 of those
requests an hour from your internet connection; paste a **GitHub token** in Settings to raise that to 5,000. A
fine-grained token with read-only access to public repositories is enough. The launcher keeps it encrypted on this PC
and sends it only to GitHub's API. **Check** shows whose token it is and how many requests are left this hour.

**Keys** in Settings shows where the **Hugging Face token**, the **vast.ai API key** and the **Civitai token** come
from, and saves or removes them. They are saved as the same plain files the apps already read, in your user profile:
the Hugging Face token file (`HF_TOKEN_PATH`, else `HF_HOME\token`, else `%USERPROFILE%\.cache\huggingface\token`,
as `hf auth login` writes it), the vastai CLI's `%USERPROFILE%\.config\vastai\vast_api_key`, and the RulZ AI Trainer's
`%USERPROFILE%\.rulztrainer\civitai_token.json`. A key set in the environment (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
`VAST_API_KEY`, `CIVITAI_TOKEN`) wins and can't be removed here. The launcher never shows a saved key and does not
check keys online. **Remove** asks first, because the file is shared: removing it takes the key away from those tools
and apps too. A key file that is a link is written through and, on Remove, only the link goes. The old
`~/.vast_api_key` is never deleted; Settings says when it still holds a key.

## The apps

Each name opens the app's source folder; **Guide** opens its guide in the wiki.

| App | Category | What it does | Guide |
| --- | --- | --- | --- |
| [RulZ AI Trainer](apps/RulzTrainer) | Training | Trains LoRAs for image and video models (Krea 2, Qwen-Image, FLUX, Z-Image, Wan 2.2, LTX and more) with a guided WebUI, on your GPU or on rented vast.ai GPUs | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/RulzTrainer) |
| [RulZ Music Trainer](apps/rulz-music-trainer) | Training | Trains music LoRAs (ACE-Step 1.5, Stable Audio 3, and experimental YuE2 and HeartMuLa) and plays every sample it makes | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Music-Trainer) |
| [RulZ LLM Trainer](apps/rulz-llm-trainer) | Training | Trains LoRA adapters for local language models on one or two 16 GB cards, including long sessions from RulZ LLM Suite, and exports them as GGUF | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Trainer) |
| [RulZ AI Trainer Optimizer](apps/RulZ-AI-Trainer-Optimizer) | Training | Suggests starting settings for a character LoRA, reads finished runs and suggests fixes. Needs no GPU | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Trainer-Optimizer) |
| [Rulz Training Captioner](apps/Rulz-Training-Captioner) | Datasets | Writes captions for training images with a vision model on your GPUs or a rented one | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Training-Captioner) |
| [RulZ Image Preparer](apps/RulZ-Image-Preparer) | Datasets | Cleans up training images (noise, JPEG damage, dark shadows) and crops them to what you describe | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Preparer) |
| [RulZ Huggingface Manager](apps/RulZ-Huggingface-Manager) | Models | Manages your Hugging Face repos and buckets, and sends models to a vast.ai instance | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/HF-Manager) |
| [RulZ Model Library](apps/RulZ-Model-Library) | Models | Lists every model file on your PC, finds duplicates and damaged copies, and renames, moves or deletes them safely | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Library) |
| [RulZ Image Organizer](apps/RulZ-Image-Organizer) | Images | Groups the faces in your photo library by person and searches it, fully offline | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Organizer) |
| [RulZ Image Tournament](apps/RulZ-Image-Tournament) | Images | Finds your favourite picture, two at a time | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Tournament) |
| [RulZ Image Crawler](apps/rulz-image-crawler) | Images | Saves the pictures from a website or folder that match your description | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Crawler) |
| [RulZ Image Grid](apps/RulZ-Image-Grid) | Images | Lays pictures out in a labelled grid and saves it as one image | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Grid) |
| [RulZ Pose and Body Match](apps/RulZ-Pose-and-Body-Match) | Images | Ranks reference images by how closely the person's body pose and facing direction match your input image | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Pose-Match) |
| [RulZ Simple Video Clip Extractor](apps/rulz-simple-video-clip-extractor) | Video | Cuts frame-accurate clips, losslessly or with NVENC, and repairs lens distortion | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor) |
| [RulZ LLM Suite](apps/rulz-llm-suite) | LLM | Runs local language models with llama.cpp: chat, tools, writing, reverse engineering and an API server | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite) |
| [RulZ Coding Agent](apps/rulz-coding-agent) | LLM | Describe an app in plain English and a local model builds it | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent) |
| [RulZ ComfyUI Launcher](apps/RulZ-ComfyUI-Launcher) | ComfyUI | Starts and stops ComfyUI servers that run inside WSL | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Launcher) |
| [RulZ Model Merger](apps/rulz-model-merger) | ComfyUI | Merges, bakes and quantizes models through ComfyUI and compares the results in sample grids | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Merger) |
| [RulZ Studio](apps/rulz-studio) | ComfyUI | Renders pictures and clips on your ComfyUI servers from recipes, edits pictures, tests LoRAs in grids and helps write prompts | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/RulZ-Studio) |
| [RulZ Workflow to Bucket Helper](apps/RulZ-Workflow-to-Bucket-Helper) | ComfyUI | Packs a ComfyUI workflow, its models and its custom nodes into a Hugging Face bucket you download onto a cloud GPU pod | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Workflow-to-Bucket) |

Four phone apps go with them. They are not installed by the launcher: press **Coding Agent for Android**,
**Writer for Android**, **Studio for Android** or **ComfyUI Remote for Android** on its home page and scan the QR
code with your phone.

| Phone app | What it does | Guide |
| --- | --- | --- |
| [RulZ Coding Agent for Android](apps/rulz-coding-agent-android) | Follow and steer RulZ Coding Agent from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App) |
| [RulZ Writer for Android](apps/rulz-writer-android) | Write in RulZ LLM Suite's Writing mode from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Writer-Android-App) |
| [RulZ Studio for Android](apps/rulz-studio-android) | Start renders and browse your gallery in RulZ Studio from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Studio-Android-App) |
| [RulZ ComfyUI Android Remote](apps/rulz-comfyui-android-remote) | Run the workflows saved on your ComfyUI server from your phone, with the live preview, over Tailscale | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Android-Remote) |

Every app builds and runs on its own from its folder in [`apps/`](apps).

## For developers

To run the launcher from source, double-click `install.bat` (needs Node.js 22 or newer), then `run.bat`.

```
npm install
node node_modules/electron/install.js   # first time only: downloads Electron
npm run dev          # run with hot reload
npm test
npm run build:win    # installer in dist/
```

Each app is released by pushing a tag named after it: `rulz-trainer-v`, `music-trainer-v`, `llm-trainer-v`,
`trainer-optimizer-v`, `training-captioner-v`, `image-preparer-v`, `hf-manager-v`, `model-library-v`, `image-organizer-v`,
`image-tournament-v`, `rulz-image-crawler-v`, `image-grid-v`, `pose-match-v`, `clip-extractor-v`, `llm-suite-v`, `coding-agent-v`,
`comfyui-launcher-v`, `model-merger-v`, `rulz-studio-v`, `workflow-to-bucket-v`, `coding-agent-android-v`, `writer-android-v`,
`studio-android-v` or `comfyui-android-remote-v`, then the version. The
launcher itself uses plain `v<version>` tags.

Building, the code layout, releasing and adding a new app are explained in
[Development and Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Development-and-Releases).

## License

Open source under the [MIT License](LICENSE). Each app in `apps/` carries its own MIT license file too.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
