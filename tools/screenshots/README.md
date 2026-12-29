# Screenshots

How the launcher's screenshots (`docs/screenshots/`), each app's catalog gallery (`catalog/<id>/screenshots/`) and
the README pictures in `apps/<folder>/docs/screenshots/` were made, and how to make them again. `01-*` is each app's
card thumbnail; the launcher lists every file in that folder.

Everything shown is demo content made for the purpose: procedurally drawn pictures, header-only model files,
scripted model replies, made-up accounts and instances, fresh settings folders and blank app profiles. No real
photos, faces, chats, datasets, training samples, accounts or app settings appear, and none of the app repos or
their `%APPDATA%`/`%LOCALAPPDATA%`/registry settings are written to. Window captures take one window only
(`QWidget.grab()`, `PrintWindow`, the DevTools protocol or Playwright), so nothing else on the desktop can end up
in a picture.

## Workspace

All demo data, profiles and raw captures go in a temp folder mapped to a drive letter, so the paths the apps
show read `R:\...` instead of `C:\Users\<name>\AppData\Local\Temp\...`:

```bat
mkdir "%TEMP%\rulz-shots"
subst R: "%TEMP%\rulz-shots"
rem ... captures ...
subst R: /d
```

Python commands use an app's own venv (no installs). `-B` keeps `__pycache__` out of the repos. `IO` below means
`"%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer\.venv\Scripts\python.exe"` (the launcher's Image
Preparer install), which has PySide6, Pillow, numpy and OpenCV. If the screen is scaled (125%, say), the Qt
harnesses still render at 100% so the images keep their sizes.

| Script | What it does |
| --- | --- |
| `make_demo_images.py` | Draws landscapes, seascapes, dunes, aurora, bokeh and geometric abstracts from random numbers. Optional EXIF dates (`--exif`, `--month-counts`) and same-name `.txt` captions (`--captions`). |
| `make_demo_gguf.py` | A fake models folder: header-only GGUF files named after well-known open models, made sparse so they show realistic sizes without using disk space. They can't be loaded. |
| `make_demo_llm_chats.py` | Three made-up chats for a RulZ LLM Suite profile. |
| `wincap.py` | ctypes helpers: find a process's windows, `PrintWindow(PW_RENDERFULLCONTENT)` a window, post key presses. |
| `cdp_capture.mjs` | Node 22+ DevTools-protocol driver: forces a viewport size, runs a list of click/check steps and saves `Page.captureScreenshot` PNGs (`*.plan.json`; `beforeShot` runs before every capture, e.g. to remove toasts). |
| `make_demo_launcher_profile.mjs` | A launcher profile with made-up installs, so the launcher's own pictures show no real install and can start none (below). |
| `capture_*.py`, `capture_coding_agent.ts`, `rulz_trainer_fake_fleet.py` | Per-app harnesses (below). |
| `build_tournament_copy.ps1` | Builds Image Tournament into a folder outside the repo (below). |
| `finalize.py` | Re-saves reviewed PNGs from `<staging>/<id>/NN-*.png` into `catalog/<id>/screenshots/` (optimized; JPEG only if one were over 1.5 MB). |

Copy the catalog images you are refreshing into a staging folder of their own (`R:\final\<id>\NN-name.png`) and run
`IO -B finalize.py R:\final "<suite>\catalog"`; pointing it at a shared `R:\out` would also take the other apps'
raw captures. README pictures keep their names in `apps/<folder>/docs/screenshots/` and are re-saved the same way
(Pillow, RGB, `optimize=True`). Then run `python tools/sync_catalog.py` so the README copies in
`catalog/<id>/repo/` follow. Look at every image before you commit it.

## launcher (Electron)

```bat
npm ci
npx electron-vite build
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-profile "R:\Programs\RulZ AI Tools" --installed rulz-trainer,image-organizer,llm-suite,coding-agent
start "" node_modules\electron\dist\electron.exe . --user-data-dir=R:\launcher-profile --remote-debugging-port=9361 --force-device-scale-factor=1
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher.plan.json
rem Close the launcher. Then the Tiles view, with every app but one installed:
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-tiles "R:\Programs\RulZ AI Tools" --not model-merger --theme dark --view tiles
start "" node_modules\electron\dist\electron.exe . --user-data-dir=R:\launcher-tiles --remote-debugging-port=9361 --force-device-scale-factor=1
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher-tiles.plan.json
rem Close the launcher. Then a launcher with nothing installed, for the Start here panel:
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-fresh "R:\Programs\RulZ AI Tools" --installed none --theme dark
start "" node_modules\electron\dist\electron.exe . --user-data-dir=R:\launcher-fresh --remote-debugging-port=9361 --force-device-scale-factor=1
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher-start-here.plan.json
rem The Workflows window with its made-up runs (docs/screenshots/workflows-*.png), in a hidden Chrome; no launcher needed:
node tools\screenshots\capture_workflows.mjs tools\screenshots\workflows.plan.json
```

A minimized window is never drawn, so with `RULZ_BACKGROUND=1` set the pictures of the launcher hang. Unset it for these starts.

Run from the suite's root, after the apps' catalog images are in place (the cards show them).
`make_demo_launcher_profile.mjs` writes the profile that `--user-data-dir` starts the launcher with (a new folder each
time). Its installs are made up: empty folders under the install folder, whose program is a batch file that does
nothing. It also lists every app as hidden from the search for installs, so the installs that are really on the PC
are not found. The Installed section is therefore demo content, and no real app can be started during a picture
run. That matters since Tiles view, where one click on a tile starts an installed app. The install folder makes the
install dialog show an `R:\` path instead of one with your user name. The script imports the catalog's TypeScript
file, which needs Node 22.18 or newer.

The first plan picks Dark, then captures the home page as cards and as a list, the Rulz Training Captioner page, its
install dialog (closed with Cancel; nothing is installed) and the home page in light mode, at 1400x900. The second
plan captures the home page as tiles (`home-tiles.png`) and clicks nothing. The third plan captures the home page
with the Start here panel (`home-start-here.png`), which shows only while nothing is installed, then opens RulZ
Coding Agent's page with a step of that panel and captures its Works with box (`app-works-with.png`).

The version numbers next to the phone apps and the apps that are not installed come from GitHub, which answers 60
requests an hour from one PC without a sign-in. A launcher with a new profile asks about every app, so about three
starts fit in an hour. Past that, an app's page says "GitHub's request limit was reached" under Details and the
phone apps show no version: wait for the time it names before you take pictures. Run npm from PowerShell (from Git
Bash its install scripts can't find node), and add `--force-device-scale-factor=1` on a scaled screen (it is in the
commands above).

## image-organizer (PySide6)

```bat
IO -B make_demo_images.py "R:\Photos\Camera Roll" --count 40 --seed 7 --exif --start 2026-03 --month-counts 4,6,6,6,6,12
IO -B make_demo_images.py "R:\Photos\Wallpapers" --count 12 --seed 21 --exif --names titles --start 2025-12 --month-counts 12
IO -B capture_image_organizer.py --data R:\io-data --folder "R:\Photos\Camera Roll" --folder "R:\Photos\Wallpapers" --out R:\out\image-organizer --readme R:\out-readme\image-organizer --viewer-file IMG_4272.jpg
```

`RULZ_DATA_DIR` points the library (and its `settings.ini`) at `--data`; `RULZ_THEME=dark`. The harness adds the
two folders to the new library, lets the normal startup scan finish (the face models find no faces, so People
stays empty and isn't shown), and grabs the Photos timeline, the viewer, the search Filters, and the Library page;
`--readme` adds the README set (dark and light timeline, viewer, filters, Choose your look). It runs without
`pillow_heif`.

## image-tournament (WinForms)

The app keeps `settings.ini` and the resumable `tournament.txt` in `%APPDATA%\RulZ Image Tournament`, rewrites
both on exit, and deletes the saved tournament if you decline its resume prompt. Since 1.2.0 it reads them from
`<RULZ_TOURNAMENT_DATA>\RulZ Image Tournament` instead when that variable is set, which the harness does. The
build script compiles the repo's sources with the same options as the app's `build.ps1` but writes only to `-Out`,
which must be outside the repo, so no `bin\` folder appears in it:

```bat
powershell -ExecutionPolicy Bypass -File build_tournament_copy.ps1 -Out R:\tt-build
IO -B make_demo_images.py R:\Tournament --count 8 --seed 33 --names titles
xcopy /e /i R:\Tournament R:\Tournament-pair
IO -B capture_image_tournament.py --exe "R:\tt-build\RulZ Image Tournament.exe" --data R:\tt-data --images R:\Tournament-pair --pair "Sea Glow 08.jpg" --out R:\out\image-tournament
IO -B capture_image_tournament.py --exe "R:\tt-build\RulZ Image Tournament.exe" --data R:\tt-data-readme --images R:\Tournament --out R:\out-readme\image-tournament --choose-look 05-choose-your-look.png --light-shot 02-light.png --shots 01-dark.png,03-split-view.png,04-synced-zoom.png --zoom-at 0.2 0.45
```

`--pair` swaps one image for itself plus a warmer colour grade, so the first match is a "which edit?" comparison;
it changes the folder, so give it a copy. The script waits for the first match, captures it (PrintWindow, client
area), posts `V` for the split view and wheel-zooms both images together. It never presses Keep or an arrow key, so
no file is moved; `--data` must be a fresh folder (the script refuses one that has a saved tournament). The app runs
DPI-unaware for that process only, so the images keep their size on a scaled screen.

## llm-suite (Electron)

```bat
cd apps\rulz-llm-suite
npm ci
npx electron-vite build
IO -B ..\..\tools\screenshots\make_demo_gguf.py R:\LLM
mkdir R:\llm-profile
echo {"modelsDir": "R:\\LLM"} > R:\llm-profile\settings.json
IO -B ..\..\tools\screenshots\make_demo_llm_chats.py R:\llm-profile
start "" node_modules\electron\dist\electron.exe . --user-data-dir=R:\llm-profile --remote-debugging-port=9335
node ..\..\tools\screenshots\cdp_capture.mjs ..\..\tools\screenshots\llm-suite.plan.json
```

`--user-data-dir` gives the app a blank profile with the three demo chats and no MCP servers; the models folder is
the demo one. Before the Reverse Engineering shot, set `re.kitDir` in the profile's `settings.json` to an empty
folder (the default is a path on the developer's PC, and its practice tasks would show) and restart the app.
Engine detection (`llama-server --version`) and GPU names are real; no model is loaded. The plan saves the README
set (`chat-dark`, `chat-light`, `choose-your-look`, `load-model`, `my-models`) and the gallery pages (Reverse
Engineering, MCP Tools, Developer, Settings); the gallery's `01-chat` is `chat-dark`. Close the app with the
window's close button or CDP `Browser.close`.

## coding-agent (Electron)

```bat
cd apps\rulz-coding-agent
npm ci
npx electron-vite build
cd ..\..
node tools\screenshots\capture_coding_agent.ts apps\rulz-coding-agent R:\out\coding-agent
```

The script starts the app's own stand-in for RulZ LLM Suite (`tests/helpers/mockRulz.ts`) with scripted replies
and drives the built app with Playwright: the first-run wizard, a to-do list app built with one approval
(`npm install`, which installs nothing), **Run my app**, a second task that edits `style.css` (the diff), the light
look, and Settings with *Let my phone connect* on (the QR code holds a throw-away pairing code for `127.0.0.1`).
Settings, projects and an empty MCP config go in `R:\out\coding-agent\work`, so the real ones are never read. A
third argument names another `electron.exe` if `npm ci` skipped Electron's download.

## training-captioner (PySide6)

```bat
IO -B make_demo_images.py R:\Dataset\landscapes --count 18 --seed 11 --captions --names dataset --size 1024
del R:\Dataset\landscapes\landscape_007.txt R:\Dataset\landscapes\landscape_013.txt R:\Dataset\landscapes\landscape_016.txt
"%LOCALAPPDATA%\Programs\RulZ AI Tools\Rulz Training Captioner\.venv\Scripts\python.exe" -B capture_training_captioner.py --appdata R:\tc-config --folder R:\Dataset\landscapes --out R:\out\training-captioner --readme R:\out-readme\training-captioner --app-dir "R:\Rulz Training Captioner"
```

`RULZ_CAPTIONER_DIR` points the app's settings at `--appdata` (use a fresh folder each run), so
`settings.json`/`prompts.json` are created there; `--app-dir` makes the Settings dialog show an `R:\` llama-server
path (an empty placeholder file). Images are added with `MainWindow._add()` (what drag-and-drop calls). Three
captions are deleted so the grid shows the "missing" state. The Settings dialog is captured with PrintWindow and
composited over the main window at its real position. No llama-server is started.

## image-preparer (PySide6)

```bat
IO -B make_demo_images.py R:\Dataset\preparer --count 12 --seed 21 --names titles --size 1600
IO -B capture_image_preparer.py --images R:\Dataset\preparer --config R:\ip-config --out R:\out\image-preparer --auto-crop "the mountain"
```

The app runs from `apps\RulZ-Image-Preparer`. The demo pictures are copied into `--config\photos` with
blotchy color noise added and saved as low-quality JPEGs, so there is something to clean up. The app's QSettings
(registry) are swapped for an .ini in `--config` and `LOCALAPPDATA` points there too; Best quality (AI) mode and
Auto crop aren't used, so no model is loaded. `02` and `03` open the `Hillside` picture (`--closeup`). `--shadow`
(`Desert`) gets a soft cloud shadow and only light damage, and `05-shadow-areas.png` paints over the whole shadow,
soft edge included, at Shadow lift 85 (until 0.5.1 a brush running past the soft edge left a bright ring there).
`--auto-crop` also saves `04-auto-crop.png`: the Auto crop screen over the picture list, showing the first
`Alpine Haze` picture (`--crop-picture`), with the text typed in before Preview is pressed. The screen is opened
the way the Auto crop button opens it, but without the PyTorch and SAM setup check and the model warm-up. Nothing in
that screen uses the model until Preview or Crop is pressed, so SAM is never loaded (the script checks this). The
picture in it is soft because the app shows the small thumbnail there until Preview is pressed.

## clip-extractor (PySide6)

```bat
"C:\simplest-video-edit\.venv\Scripts\python.exe" -B capture_clip_extractor.py --videos R:\Videos --config R:\ce-config --out R:\out\clip-extractor --readme R:\out-readme\clip-extractor --cv2-path "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer\.venv\Lib\site-packages"
```

Any venv with the app's requirements works. The harness copies the repo's own `samples\test_pattern_10s.mp4` and
`samples\skin_cast.mp4` + `skin_reference.png` (a drawn cartoon face) to `--videos`, and makes a short video of a
drawn building facade for the Distortion repair window (which needs OpenCV: `--cv2-path` adds a site-packages folder
that has it). The app's own `SIMPLECUT_SETTINGS_INI` points its preferences at `--config`, so defaults are shown
and the registry is left alone. Modal dialogs are captured from a timer inside their own event loop and then
cancelled; nothing is exported.

## rulz-trainer (NiceGUI)

The WebUI runs from a clean copy of `apps\RulzTrainer` (no outputs, configs or job file to reattach to), with a
made-up fleet of two vast.ai instances and a demo dataset:

```bat
git archive HEAD apps/RulzTrainer | tar -x -C R:\trainer
IO -B tools\screenshots\make_demo_images.py R:\trainer\apps\RulzTrainer\datasets\landscapes --count 16 --seed 11 --captions --names dataset --size 1024
set RULZ_VAST_HOME=R:\vast-home
start "" "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulzTrainer\venv\Scripts\python.exe" -B tools\screenshots\rulz_trainer_fake_fleet.py R:\trainer\apps\RulzTrainer 7899
start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --hide-scrollbars --no-first-run --disable-sync --disable-extensions --remote-debugging-port=9341 --user-data-dir=R:\chrome-trainer --window-size=1600,1000 http://127.0.0.1:7899/
node tools\screenshots\cdp_capture.mjs tools\screenshots\rulz-trainer.plan.json
node tools\screenshots\cdp_capture.mjs tools\screenshots\rulz-trainer-fleet.plan.json
```

`rulz_trainer_fake_fleet.py` swaps `rulz_fleet.Fleet` for one over `tests/test_vast_fleet.py`'s fake machines (no
ssh, no vast.ai) with demo run names, then runs `webui.py`; `RULZ_VAST_HOME` must be a fresh folder, so the real
`~/.rulz_vast` fleet is never read. Use Chrome, not Edge, for the headless browser: a new Edge profile signs itself
in to the Windows account and starts syncing. No training run is started and no model is downloaded. The Monitor's
GPU and disk tiles are real. Stop the server and the browser when done (`taskkill /PID <webui pid> /T /F`, CDP
`Browser.close`). The gallery's names differ from the README's: `01-train-settings` is `01-train-dark`,
`02-wizard-model` is `03-wizard-model`, `03-monitor` is `04-monitor`, `05-dataset` is `07-dataset`.

## rulz-image-crawler (FastAPI web page)

The app and a model server run from a suite checkout (`apps\rulz-image-crawler`) with a venv made outside it
(`pip install -e image_detection -e crawler_app`, `playwright install chromium`). Output and the image cache go to
the workspace, and the model server reads an existing copy of the model, so nothing is written to an install:

```bat
IO -B make_demo_images.py R:\Pictures\Wallpapers --count 30 --seed 17 --names titles --size 1600
powershell -ExecutionPolicy Bypass -File image_detection\scripts\start_llama_server.ps1 -ModelDir <model folder> -Gpu 1 -Port 8099
set CRAWLER_OUTPUT=R:\Image Crawler\output
set CACHE_PATH=R:\ic-cache.sqlite3
set LLAMA_URL=http://127.0.0.1:8099
VENV\python.exe -B -m crawler_app --port 8011
VENV\python.exe -B capture_image_crawler.py --folder R:\Pictures\Wallpapers --real "%TEMP%\rulz-shots" --out R:\out\rulz-image-crawler
```

It scans the demo folder for "landscapes with mountains" with the real model: the checklist the model wrote, the
matches grid, and the same run in light mode. Stop the app and the model server afterwards. (Last made 2026-10-29;
these three folder-scan pictures still match the page: what changed since shows only in website mode or when there
are errors.)

The two website pictures need no GPU:

```bat
IO -B make_demo_images.py R:\Pictures\Wallpapers --count 30 --seed 17 --names titles --size 1600
"%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Crawler\.venv\Scripts\python.exe" -B capture_image_crawler_demo.py --images R:\Pictures\Wallpapers --work R:\ic-demo --out R:\out\rulz-image-crawler
```

`capture_image_crawler_demo.py` imports the app from this checkout and serves it on port 18791 with a scripted
stand-in for the model: "Generate checklist" returns a fixed checklist for "landscapes with mountains", and each
picture is judged by the name `make_demo_images.py` gave it (mountain titles match, the rest don't), so the
confidence figures and reasons in the picture are scripted, not the model's. No llama-server is started. Any venv
with the app's packages, Playwright and its Chromium works; the launcher's install has them. `04-website` has
`https://example.com/gallery` typed in with the website options showing, before anything is started (the address
is never contacted). `05-website-run` crawls a two-page gallery of the demo pictures that the script serves on
127.0.0.1:18792. One image link on it is broken on purpose, so the Problems list has an entry. Playwright's
downloader can't resolve `*.localhost` names, so the address shows as 127.0.0.1. `--work` must be a new folder; the
demo site and the app's output go there. The server and both browsers stop when the script ends.

## hf-manager (NiceGUI)

`capture_hf_manager.py` runs the app from the suite checkout on a made-up account: who the token belongs to, the
namespace listing, repo summaries, branches, history and file listings are replaced with "demo-user" (organization
"demo-lab") and its repos, so nothing reaches huggingface.co. The vast.ai page gets a made-up attached instance
(`203.0.113.24`, an address range reserved for documentation) with demo folders and transfers; no ssh is run and
nothing reaches vast.ai. Settings go to the workspace with a fake token, and `HF_TOKEN` and the hf CLI login are
hidden, so no real token or account is read. Any venv with the app's requirements works (`nicegui`,
`huggingface_hub`), for example the launcher's install:

```bat
start "" VENV\python.exe -B capture_hf_manager.py --app "<suite>\apps\RulZ-Huggingface-Manager" --data R:\hf-data --port 8799 --choose-look
start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --hide-scrollbars --no-first-run --disable-sync --disable-extensions --remote-debugging-port=9351 --user-data-dir=R:\chrome-profile --window-size=1600,1000 http://127.0.0.1:8799/
node cdp_capture.mjs hf-manager.plan.json
```

`--choose-look` starts it as a first run, so the plan can capture the "Choose your look" dialog before it picks
Dark; it ends by switching to the light look. `07-vast-transfers.png` was taken afterwards, scrolled down the vast.ai
page. Copy `01-my-hub.png` to the app's `docs/screenshots/` too (its README shows it). Stop the server and the
browser when done.

## image-grid (WPF)

```bat
IO -B make_demo_images.py R:\Grid-demo --count 12 --seed 5 --names titles --size 1200
powershell -ExecutionPolicy Bypass -File capture_image_grid.ps1 -Build R:\grid-build -Data R:\grid-data -Images R:\Grid-demo -Out R:\grid-out\image-grid -Readme R:\grid-out-readme
IO -B -c "from PIL import Image; [Image.open(rf'R:\grid-out-readme\{n}.png').convert('RGB').save(rf'..\..\apps\RulZ-Image-Grid\docs\screenshots\{n}.jpg', quality=90, optimize=True, progressive=True) for n in ('01-dark', '02-light', '03-export-dark', '04-choose-your-look')]"
```

The app keeps `settings.ini` in `%APPDATA%\RulZ Image Grid`; since 1.2.0 it uses
`<RULZ_IMAGEGRID_DATA>\RulZ Image Grid` instead when that variable is set. The script sets it to `-Data`, which
must be a new folder. It copies `build.ps1`, `src\` and `assets\` to `-Build` (also a new folder) and builds them
there, so no `bin\` folder appears in the repo. Then it compiles `capture_image_grid.cs` against the built
`RulZ Image Grid.exe` with the same Roslyn csc and runs it. The harness opens the main window off screen with a
fresh `Settings` object and never activates a window. It adds the pictures with the app's own `AddFiles` (what a
drop calls), in the order they were drawn, then types 4 columns and the row and column labels into the side panel.
It captures the dark look, the Export window over the main window, the light look (switched with the toolbar
checkbox) and the "Choose your look" dialog. Windows are captured one at a time with PrintWindow, title bar
included (drawn inactive, because no window is activated). The Export window is placed over the main window at its
real position, with a drawn shadow. The harness process is DPI-unaware, so the images are 1600x1000 at 100% on a
scaled screen. Nothing is saved or exported. `-Readme` writes the README set as PNGs, and the last command saves
them as the README's JPEGs. The gallery's `03-export` is the README's `03-export-dark`.

## comfyui-launcher (PySide6)

```bat
python -B capture_comfyui_launcher.py --out R:\out\comfyui-launcher --readme R:\out-readme\comfyui-launcher
```

Any Python with PySide6 will do (the app needs nothing else). The script runs the app from
`apps/RulZ-ComfyUI-Launcher` with `APPDATA` pointing at a temporary folder, so nothing of yours is read or
written: each picture gets its own config file there with three demo configurations ("Main", "Second" and
"CPU test") and `Settings.theme` set to `dark` or `light`. No `wsl.exe` or `nvidia-smi` is started: the GPU
monitor, the port watcher, the distro list and the option catalog request are replaced with stand-ins that
report three made-up cards (RTX 5090, 4090, 4060 Ti) and one distro, and no server is started. The Log page is
fed with made-up text. The main window and the Preferences dialog are grabbed with `QWidget.grab()` at 100%
(1280x860 for the window; `--size` changes it). It writes `01-settings.png`, `02-log.png` and `03-preferences.png`
in the dark theme and `04-settings-light.png`, `05-log-light.png` and `06-preferences-light.png` in the light
theme, to `--out` (the catalog set) and, if given, `--readme` (the same files for the app's `docs` folder). Look
at every image, then copy the ones you keep into `catalog/comfyui-launcher/screenshots/` with `finalize.py`.

The app's README names three of them differently, in `apps/RulZ-ComfyUI-Launcher/docs/screenshots/`: `01-settings.png`
is `01-settings-dark.png`, `04-settings-light.png` is `02-settings-light.png`, and `02-log.png` is `03-log.png`.

## rulz-music-trainer (NiceGUI)

```bat
python -B capture_music_trainer.py --work R:\music-trainer --out R:\out\music-trainer --port 7891
```

Any Python with numpy, soundfile, PyYAML, torch (the app imports it; no CUDA context is made), nicegui and Playwright
will do, with Chrome installed (Playwright's `chrome` channel, headless, 1600x960 at scale 1). `--work` must be a new
folder. The script makes all the demo content there: eight short songs synthesized with numpy (chords, bass, noise-burst
drums, vinyl crackle; 24 to 60 s, 48 kHz stereo WAV) in `datasets\neon-lofi` with invented captions, lyrics, a few
`.json` files with bpm and key, and a rights file; and a finished 1200-step run in `output\neon-lofi` (a valid
`config.yaml` made with the app's own `runconfig`, a `status.json` in the contract's format with a loss curve drawn from
random numbers, five sets of two sample WAVs that move from a plain render to the dataset's sound, placeholder
checkpoints and exports, and a `train.log` in the trainer's own line format). `RULZMUSIC_APP_DIR` points the WebUI at
`--work\app`, where the harness writes the settings file, so the real app folder's settings are never read or written
(the light look the last shot switches to is saved there). The WebUI starts on `--port` (7891, so a tunnel on 7880
can stay), is driven with Playwright and is stopped with `taskkill /T` at the end.

It writes `01-monitor.png` (the finished run: loss chart and the first sample players), `02-dataset.png` (first song
expanded: waveform, caption, lyrics), `03-wizard.png` (dataset filled in), `04-train.png` (the Train page after
Create run) and `05-monitor-light.png`. The Wizard's GPU line is the real card, read with `nvidia-smi`; no training,
encoding or sampling job is started, so no GPU work happens. The Train page's run name reads `neon-lofi-2` and its
steps come from the Wizard's own recommendation, because the demo run already holds the name `neon-lofi`. The README
set is the same five files in `apps/rulz-music-trainer/docs/screenshots/`; the gallery is
`catalog/music-trainer/screenshots/` (via `finalize.py`).

## rulz-llm-trainer (NiceGUI)

```bat
python -B capture_llm_trainer.py --work R:\llm-trainer --out R:\out\llm-trainer --port 7893
```

The script itself needs only Playwright (the `chrome` channel, headless, 1600 wide at scale 1) and Chrome; the WebUI is
started with the app's own venv (`--webui-python` changes it), which has nicegui, torch and PyYAML. `--work` must be a
new folder. The script makes all the demo content there with the standard library: a finished 75-step run
`demo-qwen3-8b-chat` (a `status.json` in the trainer's format with loss and held-out curves drawn from random numbers,
tokens per second about 540, memory 12.6 of 14.8 GiB, placeholder checkpoints, a placeholder PEFT folder and GGUF file,
a logits check verdict, and a `train.log` in the trainer's line format), a shorter stopped run, and the results of a
data check (`report.json`), a fit estimate (`plan.json`) and a fit check (`fit.json`) under `output\_checks`, with the
helper jobs' records in the scratch app folder so the Data and Train pages show them. No dataset, model or real run
appears, and no training, data check or fit check is started, so no GPU work happens. `RULZLLM_APP_DIR` points the
WebUI at `--work\app` (the real app folder's settings are never read or written, and the light look the last shot
switches to is saved there), `APPDATA` at `--work\appdata` (so the Export page's default folder is a made-up LLM Suite
models folder, not this PC's), and `CUDA_VISIBLE_DEVICES=-1` keeps the WebUI from looking at a GPU. The WebUI starts on
`--port` (7893) and is stopped with `taskkill /T` at the end.

It writes `01-monitor.png` (the finished run: progress, memory, both loss charts; 1600x1240 so the charts are in it),
`02-data.png` (the data check's report and histogram), `03-train.png` (the fit estimate and the fit measured on the GPU),
`04-export.png` (checkpoint picker, PEFT folder, GGUF adapter and logits check) and `05-monitor-light.png` (1600x1240).
The README set is the same five files in `apps/rulz-llm-trainer/docs/screenshots/`; the gallery is
`catalog/llm-trainer/screenshots/` (via `finalize.py`), and `python tools/sync_catalog.py llm-trainer` copies the README
and the pictures it names.

## workflow-to-bucket (FastAPI web page)

Runs on Linux or inside WSL, with the app's requirements and Python Playwright in one environment:

```
python -B tools/screenshots/capture_workflow_to_bucket.py
```

It makes a fake ComfyUI folder in `/tmp/rulz-shots` (sparse model files named after public models, a stand-in core
node list), a made-up workflow and a made-up login (`demo-user`), runs the app in-process on port 7891 and saves the
model table, the custom node packs and the dry-run plan into `catalog/workflow-to-bucket/screenshots/`. The model
sources are real public Hub search results; nothing is written to Hugging Face.
