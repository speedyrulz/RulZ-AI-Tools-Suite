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
   first or shows you how. The dialog also warns you when the drive is short of space.

The launcher keeps itself and your apps up to date. How to use it, and a guide for every app, are in the
**[wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki)**.

## What the launcher does

Each part starts with the short version; click **More details** for the rest.

### Find and start apps

See your apps as cards, tiles or a list, and start them from the launcher, the taskbar, the tray or a keyboard shortcut.

<details>
<summary>More details</summary>

- **Sorting:** your own order, by name or by **Recently used**. Only starts made through the launcher count, not those
  from desktop or Start menu shortcuts. Settings has a button that clears the history.
- **Start here:** until you install your first app, the home page shows three ways into the suite: train a LoRA, chat
  with a local model, or work with ComfyUI.
- **Works with:** a box on an app's page that lists the apps it is used together with. An app it can't work without is
  marked **Needed** (RulZ Coding Agent needs RulZ LLM Suite). The launcher never installs a second app for you.
- **Taskbar:** pin the launcher and right-click its icon for **Recently used** (up to 5 apps) and **My apps** (the next
  7 in your own order). If an app can't start, the launcher opens on its page and says why. An app you remove from the
  list stays off it until you clear the history.

Three settings, all off at first:

- **Keep the launcher in the tray:** closing the window keeps it running next to the clock (about 200 MB of memory).
  With the update check at start on, it looks for updates every 6 hours. "Close the launcher when an app is opened" then
  hides it instead.
- **Start with Windows** (with the tray on): starts the launcher in the tray when you sign in.
- **Quick-launch shortcut:** a key combination (Ctrl+Alt+Space is suggested) opens a small search box over any program.
  Type and press Enter to start the app; Esc closes the box.

| Tiles | List |
| --- | --- |
| ![The home page as tiles, with 21 apps installed](docs/screenshots/home-tiles.png) | ![The home page as a list](docs/screenshots/home-list.png) |

| Start here | Works with |
| --- | --- |
| ![The home page before anything is installed, with the Start here panel](docs/screenshots/home-start-here.png) | ![RulZ Coding Agent's page, with RulZ LLM Suite marked as needed in the Works with box](docs/screenshots/app-works-with.png) |

</details>

### Update, go back or hold a version

Update one app or all of them, read what changed first, or go back to an older release and stay on it.

<details>
<summary>More details</summary>

- **Updates** (a chip on the home page) lists each app with an update: your version and the new one, its date and size,
  and one line from the notes of up to five releases in between. **Full notes** opens the rest on GitHub; for apps
  installed from source, **New commits** lists every change since your copy.
- **Other versions**, on an app's page, lists its 10 newest releases. **Install this version** puts one in place of
  yours. Settings saved by a newer version may not load in an older one.
- **Hold:** installing any release but the newest holds the app, and **Hold at this version** holds the one you have. A
  held app is left out of the Updates chip, the tray count and Update all until you press **Release hold**.
- **An app that is open:** **Update** offers to close it, update it and open it again. It is only asked to close, and is
  left alone while a job runs in it. For an app with its own window you tick **I saved my work** first. **Update all** asks
  once for all open apps that have a tray icon, and names at the end every app that was not updated or opened again.
- **Free space:** a message says when a drive may be too full for an update. The update goes on all the same.
- Apps installed from source can go back to a release that has a source tag (`<app>-src-v<version>`).

</details>

### See what is running, and stop it

A green **Running** dot marks apps that are open. **Stop** closes one after asking, and **GPU** shows each NVIDIA card's
memory and load.

<details>
<summary>More details</summary>

**Running**

- The launcher looks every 10 seconds while its window is showing, and finds apps whoever started them.
- AI Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Huggingface Manager and Image Crawler also
  say what they are doing: the mark then reads, for example, **Working: A training run**. *No job reported* does not
  always mean idle: runs on vast.ai, waiting queues and a run picked up again after the app restarted are not reported.
- **Keep this PC awake while an app is working** in Settings, on by default: Windows does not go to sleep by itself while
  one of these apps reports a job. The launcher asks them every 30 seconds, also from the tray. The screen can still turn
  off, and closing the lid or choosing Sleep still works.
- **Closed right after starting:** when an app you started from the launcher ends with an error within a minute, its page
  says so, with the exit code and the buttons **Check** and **Repair** (or **Reinstall latest**). With the launcher in
  the tray you get a notification.
- An app it installed is recognised by its folder, which must lie at least two levels below a drive (such as
  `D:\Apps\X`). One you added by hand is recognised by its own .exe and what that started inside its folder.

**Stopping a browser app** (RulZ AI Trainer, Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Hugging Face
Manager, Image Crawler)

- The launcher asks the app's tray icon to quit and ends nothing itself. If a job is running, or the tray can't tell,
  the tray asks you first, and No keeps the app running.
- It waits up to a minute, then offers **Check again**.
- An older version of the app may need an update first, or Quit on its tray icon. An app started without its tray can't
  be stopped from the launcher.
- **Open in browser** appears when the app's tray is running and its page answers. It opens only
  `http://127.0.0.1:<port>/`.

**Stopping any other app**

- It is asked to close as its window's close button does, so its own "are you sure" questions may appear.
- **Force stop** is offered for an app with its own .exe, installed by the launcher, that is still open after 10 seconds
  or has no window to ask. It ends only the programs of that .exe, never what they started.
- Apps started through Python or a batch file (Training Captioner, Image Preparer and others) have no Force stop: close
  them yourself if they stay open.

**Safety**

- Each program is checked by its id, program file and start time, and must really lie inside the app's folder. Other
  programs there are left alone and named as "left running".
- Two apps that share one folder can't be stopped, and an app nested inside another's folder is never counted as part
  of the outer one.
- Your answer counts for two minutes. If what runs has changed by then, the launcher asks again.
- If it can't check that the app closed, it says so and keeps the app shown as Running.

**GPU**

- The panel reads `nvidia-smi` every 5 seconds while it is open and lists which of the suite's GPU apps are running.
  Windows gives no memory figure per app.
- A GPU app's page says when a card is more than half full. It never stops a start.

</details>

### Job notifications

Get a Windows notification when a long job ends. The bell in the top bar lists the jobs of the last 7 days.

<details>
<summary>More details</summary>

- Works with RulZ AI Trainer, Music Trainer, LLM Trainer, Training Captioner, RulZ Render, Model Merger and Video
  Upscaler.
- The launcher has to be running: keep it in the tray to get notifications with its window closed.
- Each job shows its result, counts, where it ran and how long it took. Click one to open its app; **Clear** empties the
  list.
- A note holds only the job's name, result and counts, never an error, a path or a prompt.
- In Settings, **Notify me when a job ends** turns it off, each app has its own switch, and **Send a test notification**
  checks that Windows shows it.

More in the wiki: [Job notifications](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Settings-and-Launcher-Updates#job-notifications).

</details>

### Send work to the next app

**Send to** hands your pictures, dataset folder or LoRA to the next app. The launcher always asks first, and nothing is
moved, copied or changed.

<details>
<summary>More details</summary>

| From | To |
| --- | --- |
| Image Crawler, Image Organizer, Image Tournament | Image Preparer |
| Image Preparer | Training Captioner |
| Training Captioner | RulZ AI Trainer |
| RulZ AI Trainer | RulZ Render |

The button starts the launcher if it is not running. Both apps need a version with Send to; the launcher says so when the
receiving one has to be updated.

More in the wiki: [Send to](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Settings-and-Launcher-Updates#send-to).

</details>

### Maintenance

The stethoscope button checks your apps for problems, shows what uses your disk, cleans up leftovers and backs up your
settings.

<details>
<summary>More details</summary>

**Check all apps** looks at every installed app without starting any:

- The install folder and program file are there, setup finished, and the Python environment runs.
- PyTorch's CUDA is not newer than your NVIDIA driver's, and `onnxruntime` and `onnxruntime-gpu` are not both installed.
- For RulZ ComfyUI Launcher, whether WSL has `Ubuntu-24.04`. It is only a warning: WSL is needed only for a ComfyUI that
  runs there.
- The drive has room: a warning below 20 GB, a problem below 5 GB.

**Repair** appears when setup is unfinished or the Python environment does not run; nothing else is fixed for you. **Copy
report** copies the results as text, with your home folder written as `%USERPROFILE%`.

**Disk use** measures each app (program, Python environment, models, outputs, other) and the shared Hugging Face, pip and
PyTorch caches. It never follows links and deletes nothing: to delete models, use Model Library, which checks what uses
them.

**Clean up** sends two kinds of folder to the Recycle Bin, after listing each one with its size:

- `.rulz-new` folders (half-unpacked updates) and the pip cache. If the Recycle Bin is off or the folder is too big for
  it, Windows deletes it for good.
- Nothing moves while an install, update or repair runs. A folder that changed since the list was made, a list older than
  10 minutes, links, and folders that are or hold an installed app are left alone.
- `.rulz-old` folders (the previous version, kept during an update) are only listed. One can be the only copy of the app
  or hold its old models, so check it and delete it yourself.

**Settings backup** saves your apps' settings in one file and restores them on this PC or another one:

- The file also lists your installed apps. On a new PC, **Restore...** offers to install the missing ones to their default
  folders, one after another. Apps you had held are switched to that version and held again.
- Keys, tokens, commands, extra arguments, models, outputs, chats, photo libraries and run histories are never in the
  file.
- **Restore...** shows what changes. Settings that belong to one PC, addresses outside the PC, and switches that let an
  app act by itself are restored only if you tick them.
- The app must be closed, and some must have been started once. **Undo** takes the last restore back.
- What is and is not saved: [docs/settings-backup.md](docs/settings-backup.md).

| The restore list |
| --- |
| ![The restore list: settings that need a tick are shown with their value now and the value from the backup](docs/screenshots/settings-restore.png) |

</details>

### Rentals on vast.ai

The cloud button lists the GPUs you rent on vast.ai with their cost and use, and warns you about idle ones.

<details>
<summary>More details</summary>

- It shows the account of the key saved in Settings, Keys. Apps with their own key may rent on another account.
- Each instance shows its GPU, status, label, price per hour, running time, GPU use, and whether its machine is a favorite
  or ignored. The cost is "up to about": stopped time bills only the disk, and traffic is extra.
- The header adds up what running instances cost per hour, and shows the disks of stopped ones, which still bill.
- **Idle:** an instance whose GPU stayed under 5% for 30 minutes is marked as possibly idle (it may be downloading or
  uploading). **Warn about idle rentals** in Settings, on by default, checks every 5 minutes while the launcher stays in
  the tray. It only warns.
- **Credit:** the header shows the account's credit and about how long it lasts at the present price. **Warn about money on
  vast.ai** in Settings sends a notification when less than 2 hours are left, and when a rental is still billed about
  20 minutes after its job ended. Also only while the launcher stays in the tray; nothing is stopped or destroyed.
- **Ignore machine** puts the machine on the shared ignored list. It does not stop the instance.
- **Destroy…** deletes everything on the instance for good. It always asks first, with Cancel selected, and an instance no
  RulZ app labelled needs an extra tick. It is sent only once: if the answer is unclear, check vast.ai yourself. Nothing
  is ever destroyed automatically.

More in the wiki: [Rentals](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Settings-and-Launcher-Updates#rentals).

</details>

### Workflows

Runs several apps one after the other: collect pictures, prepare and caption them, train a LoRA and test it. The
**Workflows** button in the top bar opens it. You set it up once and approve it; it then works in the background, on this PC,
or with the captions, the training and the test on rented vast.ai machines within a spending limit you type.

![A running workflow](docs/screenshots/workflows-run.png)

More in the wiki, also what has not been tried yet: [Workflows](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Workflows).

### Keys and tokens

Save your Hugging Face, vast.ai, Civitai and GitHub keys once in Settings.

<details>
<summary>More details</summary>

**GitHub token:** raises GitHub's limit from 60 to 5,000 requests an hour, for updates and READMEs. A fine-grained token
with read-only access to public repositories is enough. It is kept encrypted on this PC and sent only to GitHub's API.
**Check** shows whose token it is and how many requests are left this hour.

**The other keys** are saved as the same plain files the apps already read:

| Key | File | Environment variable |
| --- | --- | --- |
| Hugging Face token | `HF_TOKEN_PATH`, else `HF_HOME\token`, else `%USERPROFILE%\.cache\huggingface\token` | `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` |
| vast.ai API key | `%USERPROFILE%\.config\vastai\vast_api_key` | `VAST_API_KEY` |
| Civitai token | `%USERPROFILE%\.rulztrainer\civitai_token.json` | `CIVITAI_TOKEN` |

- A key set in the environment wins and can't be removed in the launcher.
- The launcher never shows a saved key and does not check these three online.
- **Remove** asks first, because the file is shared: the other tools and apps lose the key too. If the file is a link,
  only the link goes.
- An old `~/.vast_api_key` is never deleted; Settings says when it still holds a key.

</details>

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
| [RulZ Model Quantization Optimizer](apps/RulZ-Model-Quantization-Optimizer) | Models | Measures which layers of a model can go to nvfp4, builds the mix and checks it, on your GPU or a rented vast.ai one | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Quantization-Optimizer) |
| [RulZ Model Library](apps/RulZ-Model-Library) | Models | Lists every model file on your PC, finds duplicates and damaged copies, and renames, moves or deletes them safely | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Library) |
| [RulZ Image Organizer](apps/RulZ-Image-Organizer) | Images | Groups the faces in your photo library by person and searches it, fully offline | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Organizer) |
| [RulZ Image Tournament](apps/RulZ-Image-Tournament) | Images | Finds your favourite picture, two at a time | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Tournament) |
| [RulZ Image Crawler](apps/rulz-image-crawler) | Images | Saves the pictures from a website or folder that match your description | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Crawler) |
| [RulZ Image Grid](apps/RulZ-Image-Grid) | Images | Lays pictures out in a labelled grid and saves it as one image | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Grid) |
| [RulZ Pose and Body Match](apps/RulZ-Pose-and-Body-Match) | Images | Ranks reference images by how closely the person's body pose and facing direction match your input image | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Pose-Match) |
| [RulZ Simple Video Clip Extractor](apps/rulz-simple-video-clip-extractor) | Video | Cuts frame-accurate clips, losslessly or with NVENC, and repairs lens distortion | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor) |
| [RulZ Video Upscaler](apps/rulz-video-upscaler) | Video | Makes videos and pictures bigger and sharper on your NVIDIA card, with extra care for the faces and objects you mark | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Video-Upscaler) |
| [RulZ LLM Suite](apps/rulz-llm-suite) | LLM | Runs local language models with llama.cpp: chat, tools, writing, reverse engineering and an API server | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite) |
| [RulZ Coding Agent](apps/rulz-coding-agent) | LLM | Describe an app in plain English and a local model builds it | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent) |
| [RulZ ComfyUI Launcher](apps/RulZ-ComfyUI-Launcher) | ComfyUI | Starts and stops ComfyUI servers in WSL or on Windows | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Launcher) |
| [RulZ Model Merger](apps/rulz-model-merger) | ComfyUI | Merges, bakes and quantizes models through ComfyUI and compares the results in sample grids | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Merger) |
| [RulZ Render](apps/rulz-studio) | ComfyUI | Renders pictures and clips on your ComfyUI servers from recipes, edits pictures, tests LoRAs in grids and helps write prompts | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/RulZ-Render) |
| [RulZ Workflow to Bucket Helper](apps/RulZ-Workflow-to-Bucket-Helper) | ComfyUI | Packs a ComfyUI workflow, its models and its custom nodes into a Hugging Face bucket you download onto a cloud GPU pod | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Workflow-to-Bucket) |
| [RulZ File Manager](apps/rulz-file-manager) | Files | Browses, searches, copies, moves and tidies the files on your PC, with Explorer's layout in the RulZ look | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/File-Manager) |

Four phone apps go with them. They are not installed by the launcher: press **Coding Agent for Android**,
**Writer for Android**, **Render for Android** or **ComfyUI Remote for Android** on its home page and scan the QR
code with your phone.

| Phone app | What it does | Guide |
| --- | --- | --- |
| [RulZ Coding Agent for Android](apps/rulz-coding-agent-android) | Follow and steer RulZ Coding Agent from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App) |
| [RulZ Writer for Android](apps/rulz-writer-android) | Write in RulZ LLM Suite's Writing mode from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Writer-Android-App) |
| [RulZ Render for Android](apps/rulz-studio-android) | Start renders and browse your gallery in RulZ Render from your phone | [Guide](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Render-Android-App) |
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

<details>
<summary>Release tags</summary>

To release an app, raise its version number in a pull request. Merging it makes GitHub Actions
([`auto-tag.yml`](.github/workflows/auto-tag.yml)) push the tag, which builds and publishes the release. A tag is the
prefix below plus the version, such as `rulz-trainer-v5.38.1`. The launcher itself uses plain `v<version>` tags.

| App | Tag prefix |
| --- | --- |
| RulZ AI Trainer | `rulz-trainer-v` |
| RulZ Music Trainer | `music-trainer-v` |
| RulZ LLM Trainer | `llm-trainer-v` |
| RulZ AI Trainer Optimizer | `trainer-optimizer-v` |
| Rulz Training Captioner | `training-captioner-v` |
| RulZ Image Preparer | `image-preparer-v` |
| RulZ Huggingface Manager | `hf-manager-v` |
| RulZ Model Quantization Optimizer | `quantization-optimizer-v` |
| RulZ Model Library | `model-library-v` |
| RulZ Image Organizer | `image-organizer-v` |
| RulZ Image Tournament | `image-tournament-v` |
| RulZ Image Crawler | `rulz-image-crawler-v` |
| RulZ Image Grid | `image-grid-v` |
| RulZ Pose and Body Match | `pose-match-v` |
| RulZ Simple Video Clip Extractor | `clip-extractor-v` |
| RulZ Video Upscaler | `rulz-video-upscaler-v` |
| RulZ LLM Suite | `llm-suite-v` |
| RulZ Coding Agent | `coding-agent-v` |
| RulZ ComfyUI Launcher | `comfyui-launcher-v` |
| RulZ Model Merger | `model-merger-v` |
| RulZ Render | `rulz-studio-v` |
| RulZ Workflow to Bucket Helper | `workflow-to-bucket-v` |
| RulZ File Manager | `file-manager-v` |
| RulZ Coding Agent for Android | `coding-agent-android-v` |
| RulZ Writer for Android | `writer-android-v` |
| RulZ Render for Android | `studio-android-v` |
| RulZ ComfyUI Android Remote | `comfyui-android-remote-v` |

</details>

Building, the code layout, releasing and adding a new app are explained in
[Development and Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Development-and-Releases).

## License

Open source under the [MIT License](LICENSE). Each app in `apps/` carries its own MIT license file too.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
