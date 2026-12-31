# RulZ AI Tools Suite

One Windows launcher for all the RulZ apps. Browse every app with its screenshots and guide, install it with one
click, keep it up to date and start it, all from one window.

![The launcher's home page](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/home-dark.png)

**Latest version: 1.66.2**. Since 1.66.0 it has [RulZ Video Upscaler](Video-Upscaler), which makes videos and pictures bigger and sharper. Since 1.65.1 it has fixes from an audit of its screens and keyboard use. Since 1.65.0 [Workflows](Workflows) is on for everyone: its button is in the top bar. Since 1.64.0 a workflow can also write the captions on a rented vast.ai machine. Since 1.63.0 a workflow whose training you stopped shows the LoRA files it saved until then. Since 1.62.6 it has speed fixes from an audit. Since 1.62.3 it has fixes from an audit of its screens. Since 1.62.1 the health check also reads the CUDA version of newer NVIDIA drivers. Since 1.62.0 Workflows (preview) can train and test on a rented vast.ai machine, within a spending limit you type. It needs RulZ AI Trainer 5.26.0. 1.61.0 can update an app that is open, install the apps of a settings backup, warn about vast.ai credit and keep the PC awake during jobs.

What changed in every version is in the [release history](Settings-and-Launcher-Updates#release-history).

<details>
<summary>What changed in recent launcher versions</summary>

- **1.66.2**: new pictures on the pages of seven apps.
- **1.66.1**: new pictures on the pages of eleven apps.
- **1.66.0**: adds [RulZ Video Upscaler](Video-Upscaler), which makes videos and pictures bigger and sharper on your NVIDIA card.
- **1.65.7**: new pictures on the pages of the launcher and eleven apps.
- **1.65.6**: headings and labels in normal letters instead of capitals.
- **1.65.5**: updated description of RulZ Pose and Body Match.
- **1.65.4**: updated descriptions of six apps.
- **1.65.3**: updated descriptions of eight apps.
- **1.65.2**: updated description of RulZ File Manager.
- **1.65.1**: fixes for small windows, keyboard use and readable colours.
- **1.65.0**: [Workflows](Workflows) is no longer a preview: its button is in the top bar for everyone, and a setting hides it.
- **1.64.0**: Workflows (preview) can write the captions on a rented vast.ai machine of its own. It needs Training Captioner 2.15.0.
- **1.63.3**: updated description of RulZ Model Quantization Optimizer, whose New job page is now a step-by-step guide.
- **1.63.2**: updated description of RulZ Model Merger.
- **1.63.1**: updated description of RulZ Model Quantization Optimizer.
- **1.63.0**: when you stopped a workflow's training, its page says how many LoRA files it saved until then, with a button that opens their folder.
- **1.62.11**: updated description of RulZ Model Merger.
- **1.62.10**: corrected install size of RulZ Image Preparer.
- **1.62.9**: speed fixes from an audit: the page of an app with a long guide shows its beginning at once.
- **1.62.8**: updated descriptions of RulZ AI Trainer and RulZ LLM Trainer.
- **1.62.7**: updated description of RulZ Simple Video Clip Extractor.
- **1.62.6**: speed fixes from an audit: app pages with a long guide open with a shorter pause, and installs and Workflows (preview) take less work in the background.
- **1.62.5**: updated descriptions of three apps.
- **1.62.4**: updated descriptions of RulZ Image Grid and RulZ Image Crawler.
- **1.62.3**: fixes from an audit of the screens: **Close** in Workflows (preview) asks first, and the install dialog names what is missing.
- **1.62.2**: fixes from an audit: installs and updates no longer hang on a full drive, and a settings backup no longer freezes the window.
- **1.62.1**: the health check also reads the CUDA version of newer NVIDIA drivers, so it can compare the installed PyTorch with it.
- **1.62.0**: Workflows (preview) can train and test a LoRA on a rented vast.ai machine, within a spending limit you type for each workflow. It needs RulZ AI Trainer 5.26.0.
- **1.61.3**: groundwork for training on a rented vast.ai machine in Workflows (preview): a spending limit, and every rented machine is ended. It cannot be chosen yet.
- **1.61.2**: Workflows (preview) no longer takes a program for ended when Windows does not say when it started.
- **1.61.1**: the **Workflows** window no longer keeps showing a run as it was when it changed twice within a moment.
- **1.61.0**: updates an open app and opens it again, installs apps from a settings backup, warns about vast.ai credit, and keeps the PC awake while an app works.
- **1.60.0**: a settings backup also holds Image Tournament's flip view, hidden names and generation settings options.
- **1.59.5**: new pictures on RulZ Image Grid's page, which show the app as it looks now.
- **1.59.4**: only corrects notes in the source code on what a settings backup leaves out for RulZ Image Grid and RulZ Pose and Body Match; the launcher works as before.
- **1.59.2**: **Settings backup** names the **Save copy** folder of RulZ Pose and Body Match correctly.
- **1.59.0**: a failed step of a workflow shows its error and the end of its log.
- **1.58.0**: a settings backup also lists your installed apps with their versions.
- **1.57.0**: warns you before an install, and when an update starts, that a drive may be too full.
- **1.56.0**: says when an app closed right after starting, and offers a check and a repair.
- **1.55.7**: the page of RulZ ComfyUI Launcher says what really happens to your servers when you close it.
- **1.55.5**: only repairs a script that makes screenshots; the launcher works as before.
- **1.55.2**: only corrects a note in the source code on what a settings backup leaves out; the launcher works as before.
- **1.55.0**: the **Updates** list also shows what each release brings for apps installed from source, such as RulZ AI
  Trainer.
- **1.54.10**: fixes from a check of the whole launcher: it also starts when the Documents folder can't be reached, a window
  whose page crashed loads again, and your work on a workflow's review screen is kept when you close the window.
- **1.54.9**: less memory after a long guide and for workflows.
- **1.54.8**: the setup no longer crashes now and then before it installs anything.
- **1.54.7**: looking for running apps every 10 seconds takes far less processor time.
- **1.54.6**: a faster start, also when a drive or share is off; a long log and the progress bar take less work; **Stop** answers sooner.
- **1.54.5**: only makes a test more reliable; the launcher works as before.
- **1.54.4**: does less work for finished workflow runs and cleans up leftover downloads while it runs.
- **1.54.3**: no longer freezes when an app is installed on a network share that is switched off.
- **1.54.2**: opens the page of an app with a long guide without a freeze, asks GitHub less often, and starts fewer
  background programs while other windows cover it.
- **1.54.1**: corrects the Python version RulZ AI Trainer Optimizer needs (3.11).
- **1.54.0**: adds [RulZ File Manager](File-Manager), a file manager in a new **Files** category.
- **1.53.2**: fixes from a check of the whole launcher.
- **1.53.0**: [Workflows (preview)](Workflows), behind a setting: one workflow collects pictures, prepares and captions
  them, trains a LoRA and tests it, on this PC. Not yet tried with real models.
- **1.52.0**: the Image Crawler, Image Preparer, Training Captioner and RulZ AI Trainer can each do their workflow step
  without a window. There is nothing new to see or use yet.
- **1.51.0**: groundwork for workflows, which will run several apps one after the other. There is nothing new to see or
  use yet.
- **1.50.0**: [RulZ Workflow to Bucket Helper](Workflow-to-Bucket) 0.2.0 runs on Windows instead of inside WSL.
  It needs Python 3.10 or newer; **Find** on its page still reaches a ComfyUI inside WSL.
- **1.49.0**: **RulZ Studio is now RulZ Render**, and its phone app RulZ Render for Android. Update it like any other
  app: its shortcuts and the entry in Windows' installed apps get the new name, and your settings and pictures stay.
  An older launcher does not offer RulZ Render 0.15.0: update the launcher first. See
  [RulZ Render](RulZ-Render).
- **1.47.0**: [RulZ Model Quantization Optimizer](Model-Quantization-Optimizer) 0.3.0 has the **Job builder**, **Mix**
  and **Verify** pages: write a job, choose the mix from its measurement and compare the result, all in the app.
- **1.46.0** adds [RulZ Model Quantization Optimizer](Model-Quantization-Optimizer) to the **Models** category: it
  measures which layers of a model can go to nvfp4, builds the mix and checks it, as jobs on your GPU or on vast.ai.
- **1.45.1** brings four app guides in the launcher up to date (LLM Suite, LLM Trainer, Coding Agent, ComfyUI
  Launcher) and corrects the Music Trainer and Model Library pages.
- **1.45.0** adds **Settings backup** to the Maintenance page. One file holds the settings of your installed apps, never a
  key. A restore shows what changes, asks for a tick where a setting belongs to one PC or opens something, and can be
  undone. See [Settings backup](Settings-and-Launcher-Updates#settings-backup).
- **1.44.0** adds **Send to**: seven apps can hand their work to the next app, from found pictures up to a trained LoRA.
  The launcher asks before it opens anything, and nothing is moved or copied. See
  [Send to](Settings-and-Launcher-Updates#send-to).
- **1.43.0** shows a Windows notification when a training run, a captioning job, a render queue or a merge ends in one of
  six apps, and keeps a list behind the bell button. See
  [Job notifications](Settings-and-Launcher-Updates#job-notifications).
- **1.42.0** adds the **Rentals** page (cloud button in the top bar) for the instances on your vast.ai account, with an
  idle warning, **Destroy** and **Ignore machine**. See
  [Rentals](Settings-and-Launcher-Updates#rentals).
- **1.41.0** adds **Keys** to Settings for the Hugging Face token, the vast.ai API key and the Civitai token. They go into
  the standard files most apps already read, and a saved key is never shown again. Model Merger 0.19.0 uses them too
  when it has no key of its own.
- **1.40.0** adds the **Maintenance** page (stethoscope button in the top bar). **Check all apps** looks at each
  installed app's folder, setup, Python, PyTorch against your NVIDIA driver, the onnxruntime clash, WSL and free space,
  with **Repair** where it helps. **Disk use** splits each app into program, Python environment, models and outputs,
  plus the shared caches. **Clean up** moves only the launcher's own unfinished-update folders and the pip cache to the
  Recycle Bin; a kept previous version is only listed, for you to check.
- **1.39.0** shows a green **Running** dot on apps that are running and adds **Stop**. A browser app (AI Trainer,
  Music Trainer, LLM Trainer, Trainer Optimizer, Model Library, Huggingface Manager, Image Crawler) is asked to quit
  through its own tray icon, which asks you first if a job is running; this needs the app versions released with 1.39.0.
  Apps started from an .exe close cleanly, with **Force stop** if they don't; Python window apps close cleanly only.
  **Open in browser** opens a running browser app's page, and the **Graphics cards** panel shows each card's memory and
  load.
- **1.38.0** adds the **Render for Android** button and QR code for
  [RulZ Render for Android](Render-Android-App), on the home page and on RulZ Render's page. It also carries the
  1.37.0 changes, which were not released on their own: RulZ Workflow to Bucket Helper in the **ComfyUI** category, and
  a **ComfyUI Remote for Android** button and QR code for the RulZ ComfyUI Android Remote phone app.
- **1.36.0** adds **Other versions** and **Hold** to an installed app's page: install one of its 10 newest releases
  (an older one too), and keep the app at that version until you release the hold.
- **1.34.0** adds [RulZ Render](RulZ-Render) to the **ComfyUI** category: text to image, LoRA tests, image edits,
  video and a prompt helper on your own ComfyUI servers.
- **1.33.0** adds [RulZ Pose and Body Match](Pose-Match): ranks reference images by how closely the body pose and
  facing direction match an input image, with a compare view and drag-and-drop into ComfyUI.
- **1.32.0** adds an optional **GitHub token** to Settings: 5,000 GitHub requests an hour instead of 60, kept
  encrypted on this PC, with **Check** to see how many are left.
- **1.31.0** adds three settings: **Keep the launcher in the tray** (closing hides it; the tray menu starts your
  apps), **Start with Windows** and a **Quick-launch shortcut** that opens a search box from any program.
- **1.30.0** turns the **Updates** chip into a list of what each update brings: the version you have and the new
  one, date and size, one line from each release in between, and **Full notes** (or **New commits** for apps
  installed from source).
- **1.29.0** adds a jump list to the launcher's taskbar icon: right-click it for **Recently used** (up to 5 apps)
  and **My apps** (the next 7 in your own order). A pick starts the app without a launcher window; if the app can't
  start, the launcher opens on its page and says why.
- **1.28.0** adds a **Works with** box to an app's page: the other apps it is used together with, each with one
  line on what it does there and whether it is installed. The install dialog says so when the app needs another app
  that is not installed (RulZ Coding Agent needs RulZ LLM Suite), and until the first app is installed the home page
  shows a **Start here** panel with three ways into the suite.
- **1.27.0** adds a third view to the home page, **Tiles**: small tiles with the app's icon and name, where one
  click starts an installed app and the tile's **...** button holds everything else. The installed apps can be
  sorted by **My order**, **Recently used** or **Name**, and Settings has **Clear launch history**.
- **1.26.0** splits **AI Training** into three categories: **Training**, **Datasets** and **Models**. The row of
  filter buttons stays on one line (categories that do not fit move into a **More** menu), and an app that is new to
  the catalog shows a **New** badge until you open its page or install it.
- **1.25.1** starts an app once when Enter is pressed twice or **Launch** is double-clicked: for 3 seconds after a
  start, another start of the same app does nothing.
- **1.25.0** makes the home page work from the keyboard: start typing to search, Up / Down pick a result, and Enter
  launches it (or opens its page when it is not installed). Search also finds apps by short words such as `hf` or
  `lora`, and the window opens at the size and place where you closed it.
- **1.24.2** updates [RulZ Simple Video Clip Extractor](Clip-Extractor)'s description (clip list, scene cuts, sound
  waveform) and the README copies of Image Organizer, Image Tournament, RulZ AI Trainer and Trainer Optimizer.
- **1.24.1** updates [RulZ LLM Trainer](LLM-Trainer)'s description for its version 0.2: one or two 16 GB cards, with
  Two copies (faster) or Split model (larger models, such as a 14B).
- **1.24.0** adds [RulZ LLM Trainer](LLM-Trainer): LoRA adapters for local language models on one 16 GB card,
  including long sessions from RulZ LLM Suite, exported as GGUF.
- **1.23.2** shows the pictures in each app's README (before, only their descriptions appeared).
- **1.23.1** corrects the app descriptions: RulZ AI Trainer's full model list, Stable Audio 3 in RulZ Music Trainer,
  and what RulZ Model Library, RulZ Model Merger and Rulz Training Captioner can do now.
- **1.23.0** adds [RulZ Model Library](Model-Library): every model file on your PC in one table (ComfyUI in WSL,
  RulZ AI Trainer outputs, LLM Suite, the Hugging Face cache, your own folders), with duplicates, damaged copies,
  Civitai names and links from LoRAs to their training runs.
- **1.22.1** fixed **Check for updates** missing a newer app version when several came out on one day.
- **1.22.0** added [RulZ Music Trainer](Music-Trainer): LoRAs for local music models, with a player for every
  sample.
- **1.21.0** added [RulZ Model Merger](Model-Merger) to the **ComfyUI** category.
- **1.20.1** keeps your installed apps and settings safe when an update or a locked file goes wrong.
- **1.20.0** added [RulZ ComfyUI Launcher](ComfyUI-Launcher), in a new **ComfyUI** category.
- **1.19.0** added the **Writer for Android** button and QR code for [RulZ Writer for Android](Writer-Android-App).
- **1.18.0** lets you drag your installed apps into the order you like (or move a selected tile with Alt+arrow
  keys).

</details>

## Get it

Download `RulZ-AI-Tools-Suite-Setup-<version>.exe` from the
[Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases/latest) and run it. Then click an app and
press **Install**. The launcher keeps itself and your apps up to date (see
[Settings and Launcher Updates](Settings-and-Launcher-Updates)).

## The apps

Click an app's name for its guide. The sidebar on the right lists every page of each guide.

| App (guide) | Category | What it does |
| --- | --- | --- |
| [RulZ AI Trainer](RulzTrainer) | Training | Trains LoRAs for image and video models (Krea 2, Qwen-Image, FLUX, Z-Image, Wan 2.2, LTX and more) with a guided WebUI, on your GPU or on rented vast.ai GPUs |
| [RulZ Music Trainer](Music-Trainer) | Training | Trains music LoRAs (ACE-Step 1.5, Stable Audio 3, and experimental YuE2 and HeartMuLa), with a player for every sample and ComfyUI-ready exports |
| [RulZ LLM Trainer](LLM-Trainer) | Training | Trains LoRA adapters for local language models on one or two 16 GB cards, including long sessions from RulZ LLM Suite, and exports them as GGUF |
| [RulZ AI Trainer Optimizer](Trainer-Optimizer) | Training | Suggests starting settings for a character LoRA in RulZ AI Trainer, reads finished runs and suggests fixes |
| [Rulz Training Captioner](Training-Captioner) | Datasets | Writes captions for training images with a vision model on your GPUs or a rented one |
| [RulZ Image Preparer](Image-Preparer) | Datasets | Cleans up training images (noise, JPEG damage, dark shadows) and crops them to what you describe |
| [RulZ Huggingface Manager](HF-Manager) | Models | Manages your Hugging Face repos and buckets, and sends models to a vast.ai instance |
| [RulZ Model Quantization Optimizer](Model-Quantization-Optimizer) | Models | Measures which layers of a model can go to nvfp4, builds the mix and checks it, on your GPU or a rented vast.ai one |
| [RulZ Model Library](Model-Library) | Models | Lists every model file on your PC, finds duplicates and damaged copies, and renames, moves or deletes them safely |
| [RulZ Image Organizer](Image-Organizer) | Images | Groups the faces in your photo library by person and searches it, fully offline |
| [RulZ Image Tournament](Image-Tournament) | Images | Finds your favourite picture, two at a time |
| [RulZ Image Crawler](Image-Crawler) | Images | Saves the pictures from a website or folder that match your description |
| [RulZ Image Grid](Image-Grid) | Images | Lays pictures out in a labelled grid and saves it as one image |
| [RulZ Pose and Body Match](Pose-Match) | Images | Ranks reference images by how closely the body pose matches an input image |
| [RulZ Simple Video Clip Extractor](Clip-Extractor) | Video | Cuts frame-accurate clips, losslessly or with NVENC, and repairs lens distortion |
| [RulZ Video Upscaler](Video-Upscaler) | Video | Makes videos and pictures bigger and sharper on your NVIDIA card, with extra care for the faces and objects you mark |
| [RulZ LLM Suite](LLM-Suite) | LLM | Runs local language models with llama.cpp or Basalt: chat, tools, writing, reverse engineering, an API server and models on rented GPUs |
| [RulZ Coding Agent](Coding-Agent) | LLM | Describe an app in plain English and a local model builds it |
| [RulZ ComfyUI Launcher](ComfyUI-Launcher) | ComfyUI | Starts and stops ComfyUI servers in WSL or on Windows |
| [RulZ Model Merger](Model-Merger) | ComfyUI | Merges, bakes and quantizes models through ComfyUI and compares the results in sample grids |
| [RulZ Workflow to Bucket Helper](Workflow-to-Bucket) | ComfyUI | Turns a ComfyUI workflow into a Hugging Face bucket with its models, custom nodes and install script, for a cloud GPU pod |
| [RulZ Render](RulZ-Render) | ComfyUI | Renders pictures and video clips with your own models and LoRAs, without building workflows |
| [RulZ File Manager](File-Manager) | Files | Browses, searches, copies, moves and tidies the files on your PC, with Explorer's layout in the RulZ look |

### Phone apps

These are not installed by the launcher: press **Coding Agent for Android**, **Writer for Android**, **Render for
Android** or **ComfyUI Remote for Android** on its home page and scan the QR code with your phone.

| App (guide) | What it does |
| --- | --- |
| [RulZ Coding Agent for Android](Coding-Agent-Android-App) | Follow and steer RulZ Coding Agent from your phone, over Tailscale |
| [RulZ Writer for Android](Writer-Android-App) | Write in RulZ LLM Suite's Writing mode, and play Adventure mode stories, from your phone |
| [RulZ Render for Android](Render-Android-App) | Start renders, watch the queue and browse the gallery of RulZ Render from your phone |
| [RulZ ComfyUI Android Remote](ComfyUI-Android-Remote) | Run your saved ComfyUI workflows from your phone and follow the live preview, over Tailscale |

Every app's source is in [apps/](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps) in this
repository, and its downloads are on the [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases)
(tagged with the app's name).

## Using the launcher

- [Installing and Updating Apps](Installing-and-Updating-Apps): browse, search, install, launch, update, repair,
  uninstall
- [Prerequisites](Prerequisites): Python, FFmpeg, Git, GPU drivers, and how the launcher installs them
- [Settings and Launcher Updates](Settings-and-Launcher-Updates): every setting, dark and light mode, how the
  launcher updates itself, release history
- [Workflows](Workflows): run several apps one after the other, from collecting pictures to a tested LoRA
- [Development and Releases](Development-and-Releases): run the launcher from source, release an app, add a new one
