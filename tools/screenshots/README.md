# Screenshots

How the launcher's screenshots (`docs/screenshots/`), each app's catalog gallery (`catalog/<id>/screenshots/`) and
the README pictures in `apps/<folder>/docs/screenshots/` were made, and how to make them again. `01-*` is each app's
card thumbnail; the launcher lists every file in that folder.

Everything shown is demo content made for the purpose: procedurally drawn pictures, header-only model files, scripted
model replies, made-up accounts and instances, fresh settings folders and blank app profiles. The people in RulZ Image
Organizer and RulZ Pose and Body Match are drawings.

No real photos, faces, chats, datasets, training samples, accounts or app settings appear, and none of the app repos or
their `%APPDATA%`/`%LOCALAPPDATA%`/registry settings are written to.

Window captures take one window only (`QWidget.grab()`, `PrintWindow`, the DevTools protocol or Playwright), so nothing
else on the desktop can end up in a picture.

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

Start every program that opens a real window through `hidden_desktop.py`. Two traps with it and with `subst`: PrintWindow
gets no WPF content on that desktop, and a program that resolves its paths (`Path.resolve`, `realpath`) shows the folder
behind `R:`, with your user name in it, so look at every path in a picture.

| Script | What it does |
| --- | --- |
| `make_demo_images.py` | Draws landscapes, seascapes, dunes, aurora, bokeh and geometric abstracts from random numbers. Optional EXIF dates (`--exif`, `--month-counts`) and same-name `.txt` captions (`--captions`), all different within one set. |
| `make_demo_gguf.py` | A fake models folder: header-only GGUF files named after well-known open models, made sparse so they show realistic sizes without using disk space. They can't be loaded. |
| `make_demo_llm_chats.py` | Three made-up chats for a RulZ LLM Suite profile. |
| `wincap.py` | ctypes helpers: find a process's windows, `PrintWindow(PW_RENDERFULLCONTENT)` a window, post key presses. |
| `cdp_capture.mjs` | Node 22+ DevTools-protocol driver: forces a viewport size, runs a list of click/check steps and saves `Page.captureScreenshot` PNGs (`*.plan.json`; `beforeShot` runs before every capture, e.g. to remove toasts). |
| `make_demo_launcher_profile.mjs` | A launcher profile with made-up installs, so the launcher's own pictures show no real install and can start none (below). |
| `capture_*.py`, `capture_*.mjs`, `capture_coding_agent.ts`, `rulz_trainer_fake_fleet.py` | Per-app harnesses (below). |
| `capture_launcher_restore.mjs` | The launcher's restore list (`settings-restore.png`): demo settings under the profile's `demo-settings`, the file dialogs answered through the main process's inspector. |
| `make_demo_numbered.py` | Nine numbered pictures (`photo-01` to `photo-09`) for the new looks of Image Grid and Image Tournament. |
| `make_demo_people.py` | Drawn people for screenshots that need faces (RulZ Image Organizer): portraits, pairs and full figures, with a list of who is in which picture. |
| `make_demo_merger.py` | Model Merger's demo folder: header-only models and LoRAs, sweeps, a verification, a report and a stand-in ComfyUI. `capture_model_merger.mjs` starts it. |
| `render_demo_pictures.py` | The drawn travel poster and scenes in RulZ Render's gallery. `capture_render.mjs` starts it. |
| `file-manager-main.cjs`, `render-main.cjs` | Electron entry points that open the built page of RulZ File Manager or RulZ Render without the app's own main process. |
| `hidden_desktop.py` | Runs a program on a Windows desktop of its own, so no window appears on your screen or takes the focus. |
| `demo_guard.py` | Checks for the Python scripts: they clear only a folder they made, and stop when their port is in use. |
| `demo_machine_preload.cjs` | A made-up computer for the Electron apps (`electron -r`): the name `demo-pc` and 21 of 96 GB of RAM in use. |
| `fake_gpu_tools.cs` | Stand-ins for `nvidia-smi.exe` and `llama-server.exe` with two made-up, nearly idle cards, for RulZ LLM Suite. |
| `rulz_trainer_fake_pc.py` | Made-up GPUs, memory and free disk space for RulZ AI Trainer's pictures. |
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
set "USERPROFILE=R:\launcher-home"
set "APPDATA=R:\launcher-home\AppData\Roaming"
set "LOCALAPPDATA=R:\launcher-home\AppData\Local"
set CUDA_VISIBLE_DEVICES=-1
python -B tools\screenshots\hidden_desktop.py --desktop rulz-shots-launcher --detach -- node_modules\electron\dist\electron.exe "<suite>" --user-data-dir=R:\launcher-profile --remote-debugging-port=9361 --force-device-scale-factor=1 --disable-gpu
rem (run each hidden_desktop.py line in its own window: it stays until the launcher ends)
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher.plan.json
rem Close the launcher. Then the Tiles view, with every app but one installed:
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-tiles "R:\Programs\RulZ AI Tools" --not model-merger --theme dark --view tiles
python -B tools\screenshots\hidden_desktop.py --desktop rulz-shots-launcher --detach -- node_modules\electron\dist\electron.exe "<suite>" --user-data-dir=R:\launcher-tiles --remote-debugging-port=9361 --force-device-scale-factor=1 --disable-gpu
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher-tiles.plan.json
rem Close it. Then a launcher with nothing installed, for the Start here panel:
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-fresh "R:\Programs\RulZ AI Tools" --installed none --theme dark
python -B tools\screenshots\hidden_desktop.py --desktop rulz-shots-launcher --detach -- node_modules\electron\dist\electron.exe "<suite>" --user-data-dir=R:\launcher-fresh --remote-debugging-port=9361 --force-device-scale-factor=1 --disable-gpu
node tools\screenshots\cdp_capture.mjs tools\screenshots\launcher-start-here.plan.json
rem Close it. Then the restore list, started with an inspector port too:
node tools\screenshots\make_demo_launcher_profile.mjs R:\launcher-restore "R:\Programs\RulZ AI Tools" --installed rulz-trainer,image-organizer,llm-suite,coding-agent --theme dark --version 1.0.0
python -B tools\screenshots\hidden_desktop.py --desktop rulz-shots-launcher --detach -- node_modules\electron\dist\electron.exe "<suite>" --user-data-dir=R:\launcher-restore --remote-debugging-port=9361 --force-device-scale-factor=1 --disable-gpu --inspect=127.0.0.1:9363
node tools\screenshots\capture_launcher_restore.mjs R:\launcher-restore R:\out\launcher
rem The Workflows window with its made-up runs (docs/screenshots/workflows-*.png), in a hidden Chrome; no launcher needed:
node tools\screenshots\capture_workflows.mjs tools\screenshots\workflows.plan.json
```

`hidden_desktop.py` puts the launcher on a desktop of its own and removes `RULZ_BACKGROUND` (a minimized window is
never drawn). The profile folder variables keep the launcher from reading your key files. With `--user-data-dir`, back
up and restore use only the profile's `demo-settings` folder. The Requirements boxes show the PC's real Python and git
versions, GPU names and driver.

Run from the suite's root, after the apps' catalog images are in place (the cards show them).
`make_demo_launcher_profile.mjs` writes the profile that `--user-data-dir` starts the launcher with (a new folder each
time).

Its installs are made up: empty folders under the install folder, whose program is a batch file that does nothing. It
also lists every app as hidden from the search for installs, so the installs that are really on the PC are not found.

The Installed section is therefore demo content, and no real app can be started during a picture run. That matters since
Tiles view, where one click on a tile starts an installed app.

The install folder makes the install dialog show an `R:\` path instead of one with your user name. The script imports
the catalog's TypeScript file, which needs Node 22.18 or newer.

The first plan picks Dark, then captures the home page as cards and as a list, the Rulz Training Captioner page, its
install dialog (closed with Cancel; nothing is installed) and the home page in light mode, at 1400x900.

The second plan captures the home page as tiles (`home-tiles.png`) and clicks nothing.

The third plan captures the home page with the Start here panel (`home-start-here.png`), which shows only while nothing
is installed, then opens RulZ Coding Agent's page with a step of that panel and captures its Works with box
(`app-works-with.png`).

The version numbers next to the phone apps and the apps that are not installed come from GitHub, which answers 60
requests an hour from one PC without a sign-in.

A launcher with a new profile asks about every app, so about three starts fit in an hour.

Past that, an app's page says "GitHub's request limit was reached" under Details and the phone apps show no version:
wait for the time it names before you take pictures.

Run npm from PowerShell (from Git Bash its install scripts can't find node), and add `--force-device-scale-factor=1` on
a scaled screen (it is in the commands above).

## image-organizer (PySide6)

```bat
set CUDA_VISIBLE_DEVICES=-1
IO -B hidden_desktop.py -- IO -B capture_image_organizer.py --work R:\io-demo --photos R:\Photos --out R:\final
```

One run makes all 20 files (README, catalog gallery and wiki) under their repo paths below `--out`. It takes a few minutes, so start it in the background.

`--work` (app data) must be a new folder or one a capture script made, and is cleared on every run. `--photos` is where the demo photos go, under the same rule; only its `Camera Roll` and `Wallpapers` folders are cleared.

The Library and the viewer show this path, so name a short one such as `R:\Photos`. Without `--photos` the pictures go to `Photos` below `--work`.

The library is made up: `make_demo_people.py` draws 12 people with first names (portraits, pairs, full figures standing and sitting), and `make_demo_images.py` adds landscapes. No photo of a real person is used. `RULZ_DATA_DIR`, `APPDATA`, `LOCALAPPDATA`, `USERPROFILE` and `TEMP` point below `--work`, and the script stops if Python opened a file under your real profile.

The app's face models run on the CPU and find every drawn face, but cannot tell the drawings apart (the scan puts them all in one person).

So after the scan the script writes with the app's own `Database` methods: who is who, six names, the expressions and poses, and "not the same person" for every pair (or People would ask "Same person?" about everyone).

One of Marcus's faces is left unsorted on purpose: it is the one "Review suggestions" shows.

Its real score would be far above the grouping threshold (0.40), so the script writes it a made-up embedding and checks that the app then offers it at 33 to 38%.

The script also sets the Library status to "Up to date.", because a second scan would regroup the drawings.

Traps:
- The face finder misses very large faces: keep a drawn head at about 0.27 of the picture's height or less.
- Full figures are square pictures, or the square tiles cut off the heads.
- Hair that hangs behind the head is drawn under the body, or it looks like a beard.
- People fit the 1360x860 window as two rows of six (6 named, 6 unnamed). More would cut the last row's names.
- Months are set in `scenes()`: Marcus, Priya and the standing figures have a few pictures in each of a few months, so a person's page, a search and the Standing filter show real-looking rows. The three viewer pictures are dated June; a date too long for one line of the info panel is written short.
- It runs without `pillow_heif`.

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
IO -B make_demo_numbered.py R:\tt-photos
IO -B hidden_desktop.py -- IO -B capture_image_tournament.py --exe "R:\tt-build\RulZ Image Tournament.exe" --data R:\tt-data --images R:\Tournament-pair --pair "Sea Glow 08.jpg" --out R:\out\image-tournament
IO -B hidden_desktop.py -- IO -B capture_image_tournament.py --exe "R:\tt-build\RulZ Image Tournament.exe" --data R:\tt-data-readme --images R:\Tournament --out R:\out-readme\image-tournament --choose-look 05-choose-your-look.png --light-shot 02-light.png --shots 01-dark.png,03-split-view.png,04-synced-zoom.png --zoom-at 0.2 0.45
IO -B hidden_desktop.py -- IO -B capture_image_tournament.py --exe "R:\tt-build\RulZ Image Tournament.exe" --data R:\tt-data-new --images R:\tt-photos --out R:\out-readme\image-tournament --new-look --shots 06-new-look-preview.png,,
```

`--pair` swaps one image for itself plus a warmer colour grade, so the first match is a "which edit?" comparison; it
changes the folder, so give it a copy.

The script waits for the first match, captures it (PrintWindow, client area), posts `V` for the split view and
wheel-zooms both images together.

It never presses Keep or an arrow key, so no file is moved; `--data` must be a fresh folder (the script refuses one that
has a saved tournament).

The app runs DPI-unaware for that process only, so the images keep their size on a scaled screen.

`hidden_desktop.py` keeps the windows off your screen. `--new-look` starts the app with `ui=new` on
`make_demo_numbered.py`'s nine pictures and captures the whole window at 1440x900, title bar included
(`06-new-look-preview.png`).

## llm-suite (Electron)

```bat
cd apps\rulz-llm-suite
npm ci
npx electron-vite build
IO -B ..\..\tools\screenshots\make_demo_gguf.py R:\LLM
mkdir R:\llm-profile R:\llm-bin R:\llm-engine R:\re-training-kit R:\llm-home\AppData\Roaming R:\llm-home\AppData\Local
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
%CSC% /nologo /out:R:\llm-bin\nvidia-smi.exe ..\..\tools\screenshots\fake_gpu_tools.cs
%CSC% /nologo /out:R:\llm-engine\llama-server.exe ..\..\tools\screenshots\fake_gpu_tools.cs
echo {"modelsDir": "R:\\LLM", "enginePath": "R:\\llm-engine", "re": {"kitDir": "R:\\re-training-kit"}} > R:\llm-profile\settings.json
IO -B ..\..\tools\screenshots\make_demo_llm_chats.py R:\llm-profile
set HF_HOME=
set USERPROFILE=R:\llm-home
set APPDATA=R:\llm-home\AppData\Roaming
set LOCALAPPDATA=R:\llm-home\AppData\Local
set "PATH=R:\llm-bin;%PATH%"
python -B ..\..\tools\screenshots\hidden_desktop.py --desktop rulz-shots-electron --detach -- ..\..\node_modules\electron\dist\electron.exe -r ..\..\tools\screenshots\demo_machine_preload.cjs . --user-data-dir=R:\llm-profile --remote-debugging-port=9335 --disable-gpu --force-device-scale-factor=1 --disable-backgrounding-occluded-windows --disable-renderer-backgrounding
rem In a second window:
node ..\..\tools\screenshots\cdp_capture.mjs ..\..\tools\screenshots\llm-suite.plan.json
rem Close the app with CDP Browser.close.
```

`--user-data-dir` gives the app a blank profile with the three demo chats and no MCP servers, and the made-up home
folder keeps it from reading this user's keys and tokens.

`re.kitDir` is an empty folder (the default is a path on the developer's PC, and its practice tasks would show).

Nothing of the PC's hardware shows: the memory meters come from the stand-in `nvidia-smi` (first on `PATH`) and from
`demo_machine_preload.cjs` (RAM), and the engine version and devices in Settings from the stand-in `llama-server` in
`enginePath`. No model can be loaded.

Without the two backgrounding flags the rail can highlight the wrong page. `choose-your-look` needs a new profile folder
each run.

The plan saves the README set (`chat-dark`, `chat-light`, `choose-your-look`, `load-model`, `my-models`) and the gallery
pages (Reverse Engineering, MCP Tools, Developer, Settings); the gallery's `01-chat` is `chat-dark`, `02-my-models` is
`my-models` and `03-load-model` is `load-model`.

## coding-agent (Electron)

```bat
cd apps\rulz-coding-agent
npm ci
npx electron-vite build
cd ..\..
python -B tools\screenshots\hidden_desktop.py --log R:\ca.log -- node tools\screenshots\capture_coding_agent.ts apps\rulz-coding-agent R:\out\coding-agent node_modules\electron\dist\electron.exe
```

The script starts the app's own stand-in for RulZ LLM Suite (`tests/helpers/mockRulz.ts`) with scripted replies and
drives the built app with Playwright: the first-run wizard, a to-do list app built with one approval (`npm install`,
which installs nothing), **Run my app**, a second task that edits `style.css` (the diff), the light look, and Settings
with *Let my phone connect* on (the QR code holds a throw-away pairing code for `127.0.0.1`).

The QR code also holds the computer's name, so the script loads `demo_machine_preload.cjs` into the app, which names it
`demo-pc`, and stops before the first picture if that did not take.

Settings, projects and an empty MCP config go in `R:\out\coding-agent\work`, so the real ones are never read. Ports 3000
and 7432 must be free. The third argument names the `electron.exe` to use when `npm ci` skipped Electron's download.

Set `USERPROFILE`, `APPDATA` and `LOCALAPPDATA` to a made-up home folder first.

## training-captioner (PySide6)

```bat
IO -B make_demo_images.py R:\Dataset\landscapes --count 18 --seed 11 --captions --names dataset --size 1024
del R:\Dataset\landscapes\landscape_007.txt R:\Dataset\landscapes\landscape_013.txt R:\Dataset\landscapes\landscape_016.txt
IO -B make_demo_images.py R:\NewLook\landscapes --count 12 --seed 11 --captions --names dataset --size 1024
set TC="%LOCALAPPDATA%\Programs\RulZ AI Tools\Rulz Training Captioner\.venv\Scripts\python.exe"
%TC% -B hidden_desktop.py --desktop rulz-shots-captioner -- %TC% -B capture_training_captioner.py --appdata R:\tc-config --folder R:\Dataset\landscapes --out R:\out\training-captioner --readme R:\out-readme\training-captioner --app-dir "R:\Rulz Training Captioner" --new-look-folder R:\NewLook\landscapes
```

`RULZ_CAPTIONER_DIR` points the app's settings at `--appdata` (use a fresh folder each run), so
`settings.json`/`prompts.json` are created there, and the user folders point there too; `--app-dir` makes the Settings
dialog show an `R:\` llama-server path (an empty placeholder file).

Images are added with `MainWindow._add()` (what drag-and-drop calls). Three captions are deleted so the grid shows the
"missing" state. The demo captions are all different, so no card is marked "duplicate".

The Settings dialog is captured with PrintWindow and composited over the main window at its real position.
`--new-look-folder` (12 pictures of its own; the captions of a copy are rewritten, one of them into a refusal) adds
`06-new-look.png`.

The "Choose your look" dialog's bottom margin is trimmed a few pixels so the picture stays 528x374. No llama-server is
started.

## image-preparer (PySide6)

```bat
IO -B make_demo_images.py R:\Dataset\preparer --count 12 --seed 21 --names titles --size 1600
IO -B hidden_desktop.py --log R:\ip.log -- IO -B capture_image_preparer.py --images R:\Dataset\preparer --config R:\ip-config --out R:\out\image-preparer --auto-crop "the mountain"
```

The app runs from `apps\RulZ-Image-Preparer`. `--config` and `--out` must be new, empty or made by this script before.
The demo pictures are copied into `--config\photos` with blotchy color noise added and saved as low-quality JPEGs, so
there is something to clean up.

The app's QSettings (registry) are swapped for an .ini in `--config`, and `LOCALAPPDATA`, `APPDATA`, `USERPROFILE` and
`TEMP` point below it.

Best quality (AI) mode, the Remove brush and Auto crop's Preview aren't used, so no model is loaded (the script stops if
PyTorch or onnxruntime got imported). `02` and `03` open the `Hillside` picture (`--closeup`).

`--shadow` (`Desert`) gets a soft cloud shadow and only light damage, and `05-shadow-areas.png` paints over the whole
shadow, soft edge included, at Shadow lift 85.

`--auto-crop` also saves `04-auto-crop.png`: the Auto crop screen over the picture list, showing the first `Alpine Haze`
picture (`--crop-picture`, which must be one of the selected ones), with the text typed in before Preview is pressed.

The `--crop-select` pictures (6 of the 12 by default) are selected first, as a user can, so Auto crop takes only those
and they all fit in its thumbnail strip without scrolling. The script stops if any in the strip overlap or are cut off.

The screen is opened the way the Auto crop button opens it, but without the PyTorch and SAM setup check and the model
warm-up. Its `Keep near-duplicates` box only shows after a real search with "Each match separately", so it is not in the
picture.

The windows go to a monitor at 100 % display scaling if there is one, because Windows draws title bars at the monitor's
scaling; without one Qt is scaled with `QT_SCALE_FACTOR` and title bars come out at the display's scaling.

## clip-extractor (PySide6)

```bat
"C:\simplest-video-edit\.venv\Scripts\python.exe" -B hidden_desktop.py --log R:\ce.log -- "C:\simplest-video-edit\.venv\Scripts\python.exe" -B capture_clip_extractor.py --videos R:\Videos --config R:\ce-config --out R:\out\clip-extractor --readme R:\out-readme\clip-extractor --cv2-path "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer\.venv\Lib\site-packages"
```

Any venv with the app's requirements works, and `ffmpeg` and `ffprobe` must be on PATH. That venv has no OpenCV, which
the Distortion repair window needs: `--cv2-path` adds a site-packages folder that has it (same Python version; the one
above is only read).

`--videos`, `--out` and `--readme` must be new, empty or made by this script before; so must `--config`, which is
cleared.

The harness copies the repo's own `samples\test_pattern_10s.mp4` and `samples\skin_cast.mp4` + `skin_reference.png` (a
drawn cartoon face) to `--videos`, and makes a video of a drawn building facade and one of six scenes.

The app's own `SIMPLECUT_SETTINGS_INI` points its preferences at `--config`, so defaults are shown and the registry is
left alone; `LOCALAPPDATA`, `APPDATA`, `USERPROFILE` and `TEMP` point there too.

The theme is applied once more before the main window is made, as the app's `main()` does; without that the menu and
status bar text is smaller until the theme is switched.

Modal dialogs are moved to the middle of the main window, captured from a timer inside their own event loop and then
cancelled; nothing is exported or played.

The Export dialog's Output line and the colour match window's photo name are set to `R:\Videos\...`, whatever `--videos`
is. The encoder list is fixed in the app's code, so no made-up GPU is needed. `distortion-repair.png` and
`05-distortion-repair.png` are the same grab.

There is no `export-dialog.png` in the README set. Windows are placed on a 100 % monitor as for Image Preparer.

## rulz-trainer (new UI and classic NiceGUI)

Pictures 01-07 and 12 are the classic UI at `/classic`; 08-11 are the new UI. Work in a clean copy of the app:

```
git archive HEAD apps/RulzTrainer | tar -x -C R:\trainer\app
python -B tools\screenshots\make_demo_images.py R:\trainer\app\apps\RulzTrainer\datasets\landscapes --count 16 --seed 11 --captions --names dataset --size 1024
```

For the WebUI process set RULZ_BACKGROUND=1, CUDA_VISIBLE_DEVICES=-1, HF_HUB_OFFLINE=1, PYTHONUTF8=1; put USERPROFILE,
HOME, HF_HOME, APPDATA, LOCALAPPDATA, RULZ_TRAINER_HOME, RULZ_VAST_HOME, RULZ_VAST_MACHINES_FILE, RULZ_SEND_DIR and
RULZ_EVENTS_DIR in the workspace; clear CIVITAI_TOKEN, HF_TOKEN, HUGGING_FACE_HUB_TOKEN and VAST_API_KEY. Do not set
these for Chrome: it did not open its debugging port with them.

```
<app venv python> -B tools\screenshots\rulz_trainer_fake_fleet.py R:\trainer\app\apps\RulzTrainer 7899
chrome --headless=new --disable-gpu --hide-scrollbars --no-first-run --disable-sync --disable-extensions --remote-debugging-port=9341 --user-data-dir=R:\trainer\chrome --window-size=1600,1000 http://127.0.0.1:7899/classic
node tools\screenshots\cdp_capture.mjs tools\screenshots\rulz-trainer.plan.json
node tools\screenshots\cdp_capture.mjs tools\screenshots\rulz-trainer-fleet.plan.json
python -B tools\screenshots\capture_rulz_trainer_new_ui.py --app R:\trainer\app\apps\RulzTrainer --venv-python "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulzTrainer\venv\Scripts\python.exe" --work R:\trainer\newui --out R:\out\rulz-trainer
```

Run the main plan first, with a fresh Chrome profile (05 is the first-visit dialog), then the fleet plan in the same
browser; it takes 06 at the top of the Fleet page. `--work` must not exist yet; the script needs Pillow and Playwright
with the Chrome channel. Copy the results to apps/RulzTrainer/docs/screenshots. The gallery is a byte copy: 09 to
`01-guided`, 11 to `02-run-page`, 08 to `03-runs`, 10 to `04-all-settings`. Then `python -B tools\sync_catalog.py
rulz-trainer`, and restore `catalog/rulz-trainer/README.md` if only its line endings changed.

`rulz_trainer_fake_fleet.py` swaps `rulz_fleet.Fleet` for one over `tests/test_vast_fleet.py`'s fake machines (no ssh,
no vast.ai) with demo run names, then runs `webui.py`.

Nothing shown is read from the PC: `rulz_trainer_fake_pc.py` makes up its GPUs (an idle RTX 5090 and RTX 3090, as in the
mock server), system memory and free disk space for the classic UI.

The demo server for 09 and 10 gets the same memory and disk, and no nvidia-smi, so its rail has no GPU meters.

08 and 11 come from `web/dev/mock-server.mjs`, which has its own made-up readings; a copy of it is run with the
fixture's personal names replaced by `demo`.

Use Chrome, not Edge, for the headless browser: a new Edge profile signs itself in to the Windows account and starts
syncing. No training run is started and no model is downloaded. Stop the server and the browser by their process ids
when done. Trap: the demo server resolves a `subst` drive to its real path, so the Guided Dataset step shows the
Windows user folder; do not picture that step.

## rulz-image-crawler (FastAPI web page)

All five pictures come from one script and need no GPU, model or llama-server:

```bat
IO -B make_demo_images.py R:\Pictures\Wallpapers --count 30 --seed 17 --names titles --size 1600
"%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Crawler\.venv\Scripts\python.exe" -B capture_image_crawler_demo.py --images R:\Pictures\Wallpapers --work "R:\Image Crawler" --out R:\out\rulz-image-crawler
```

Any venv with the app's packages, Playwright and its Chromium works; the launcher's install has them. The app is
imported from this checkout and served on port 18791, the demo gallery on 18792. Both browsers are headless with
`--disable-gpu`, so no window opens. The script stops both servers when it ends.

**What is made up.** A scripted stand-in replaces the model: "Generate checklist" returns a fixed checklist for
"landscapes with mountains", and each picture is judged by the name `make_demo_images.py` gave it (mountain titles
match, the rest don't). So the checklist, confidence figures and reasons in the pictures are scripted.

- `01-matches`, `03-light-mode`: a finished scan of the demo folder, matches in the dark look, then progress and
  matches in the light look.
- `02-checklist`: the folder search set up, with one saved checklist.
- `04-website`: the website options, with `https://example.com/gallery` typed in (never started, so never
  contacted) and the closed Search queue and Sign-ins panels below.
- `05-website-run`: a crawl of a two-page gallery of the demo pictures on 127.0.0.1, with one image link broken on
  purpose so the Problems list has an entry.

`02` and `04` are taller than 960 px: the script sizes the window to fit the whole form.

**Traps.**

- `--work` is cleared at each run. It must be new, empty or made by this script. The app's output, saved
  checklists, queue, sign-ins and export settings go there, and `APPDATA`, `LOCALAPPDATA`, `USERPROFILE` and `TEMP`
  point there. Playwright's browsers are still run from where Playwright installed them.
- The app resolves paths, which turns a `subst` drive into the folder behind it, with your user name. The script
  switches that off (`os.path.realpath`), shows the parent of `--work` as `R:\` and stops if a private path is on the
  page. Keep `--images` and `--work` in the same workspace.
- A headless browser reports notifications as blocked and the page says so. The script makes the page see "not
  asked yet".
- Playwright's downloader can't resolve `*.localhost` names, so the crawled address shows as 127.0.0.1.

## hf-manager (NiceGUI)

`capture_hf_manager.py` runs the app from the suite checkout on a made-up account: who the token belongs to, the
namespace listing, repo summaries, branches, history and file listings are replaced with "demo-user" (organization
"demo-lab") and its repos, so nothing reaches huggingface.co.

The vast.ai page gets a made-up attached instance (`203.0.113.24`, an address range reserved for documentation) with
demo folders and transfers; no ssh is run and nothing reaches vast.ai.

Settings go to the workspace with a fake token, and `HF_TOKEN` and the hf CLI login are hidden, so no real token or
account is read. Any venv with the app's requirements works (`nicegui`, `huggingface_hub`), for example the launcher's
install:

```bat
start "" VENV\python.exe -B capture_hf_manager.py --app "<suite>\apps\RulZ-Huggingface-Manager" --data R:\hf-data --port 8799 --choose-look
start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu --hide-scrollbars --no-first-run --disable-sync --disable-extensions --remote-debugging-port=9351 --user-data-dir=R:\chrome-profile --window-size=1600,1000 http://127.0.0.1:8799/
node cdp_capture.mjs hf-manager.plan.json
rem Stop both. Then the new look, with a new --data folder:
start "" VENV\python.exe -B capture_hf_manager.py --app "<suite>\apps\RulZ-Huggingface-Manager" --data R:\hf-new --port 8799 --new-look
rem Headless Chrome as above, then:
node cdp_capture.mjs hf-manager-new-look.plan.json
```

`--choose-look` starts it as a first run, so the plan can capture the "Choose your look" dialog before it picks
Dark; it ends by switching to the light look. The first plan also
takes `07-vast-transfers.png` (scrolled down the vast.ai page). `--new-look` shows a made-up running upload and free
space; its plan takes `02-new-look.png` at 1280x800. Copy `01-my-hub.png` and `02-new-look.png` to the app's
`docs/screenshots/` too. Stop the server and the
browser when done.

## image-grid (WPF)

```bat
IO -B make_demo_images.py R:\Grid-demo --count 12 --seed 5 --names titles --size 1200
IO -B make_demo_numbered.py R:\Grid-photos
IO -B hidden_desktop.py -- powershell -ExecutionPolicy Bypass -File "<suite>\tools\screenshots\capture_image_grid.ps1" -Build R:\grid-build -Data R:\grid-data -Images R:\Grid-demo -Out R:\grid-out\image-grid -Readme R:\grid-out-readme -Photos R:\Grid-photos
IO -B -c "from PIL import Image; [Image.open(rf'R:\grid-out-readme\{n}.png').convert('RGB').save(rf'..\..\apps\RulZ-Image-Grid\docs\screenshots\{n}.jpg', quality=90, optimize=True, progressive=True) for n in ('01-dark', '02-light', '03-export-dark', '04-choose-your-look', '05-new-look-preview')]"
```

The app keeps `settings.ini` in `%APPDATA%\RulZ Image Grid`; since 1.2.0 it uses `<RULZ_IMAGEGRID_DATA>\RulZ Image Grid`
instead when that variable is set. The script sets it to `-Data`, which must be a new folder.

It copies `build.ps1`, `src\` and `assets\` to `-Build` (also a new folder) and builds them there, so no `bin\` folder
appears in the repo. Then it compiles `capture_image_grid.cs` against the built `RulZ Image Grid.exe` with the same
Roslyn csc and runs it.

The harness opens the main window off screen with a fresh `Settings` object and never activates a window.

It adds the pictures with the app's own `AddFiles` (what a drop calls), in the order they were drawn, then types 4
columns and the row and column labels into the side panel.

It captures the dark look, the Export window over the main window, the light look (switched with the toolbar checkbox)
and the "Choose your look" dialog.

Windows are captured one at a time: PrintWindow for the title bar (drawn inactive, because no window is activated) and
`RenderTargetBitmap` for the content, because PrintWindow gets no WPF content on a hidden desktop.

The Export window is placed over the main window at its real position, with a drawn shadow. The harness process is
DPI-unaware and scales the DWM frame bounds back to 96 DPI, so the images are 1600x1000 on a scaled screen.

Nothing is saved or exported. `-Readme` writes the README set as PNGs, and the last command saves them as the README's
JPEGs. The gallery's `03-export` is the README's `03-export-dark`.

With `-Photos` it then switches to the new look, dark, with the nine numbered pictures in three columns, and saves
`05-new-look-preview.png` (1440x900).

## comfyui-launcher (PySide6)

```bat
python -B hidden_desktop.py -- python -B capture_comfyui_launcher.py --work R:\comfy --out R:\final
```

Any Python with PySide6 and Pillow will do. `--out` is a folder laid out like the repository: the pictures go to
`catalog/comfyui-launcher/screenshots/` and `apps/RulZ-ComfyUI-Launcher/docs/screenshots/` below it, under both sets'
own names. Look at every image, then copy them over the repository (no `finalize.py` needed).

The app runs from `apps/RulZ-ComfyUI-Launcher`; `APPDATA`, `LOCALAPPDATA`, `USERPROFILE` and `TEMP` point below
`--work`. Made up: three Windows configurations ("Main", "Second", "CPU test") with a ComfyUI folder `C:\ComfyUI`
that is never looked at, two graphics cards (RTX 5090, 4090) and the log text. Stand-ins replace the GPU monitor,
the port watcher and the Python search; `wsl.exe`, `subprocess.Popen` and network connections stop the script.
There is no tray icon. The window is 1280x860 at 100 % (`--size` changes it).

Traps: with three cards or more the status strip shortens its text, so there are two. The repository has no pictures of
the Preferences dialog, so the script takes none.

## rulz-music-trainer (NiceGUI)

```bat
set CUDA_VISIBLE_DEVICES=-1
python -B tools\screenshots\hidden_desktop.py --log R:\music-trainer.log -- python -B tools\screenshots\capture_music_trainer.py --work R:\music-trainer --out R:\out\music-trainer --port 7891 --webui-python "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulzMusicTrainer\venv\Scripts\python.exe"
```

The script needs a Python with numpy, soundfile, PyYAML, torch and Playwright, with Chrome installed (headless, 1600x960 at scale 1). `--webui-python` starts the WebUI with the app's own venv. `--work` is a new folder, or one an earlier run of the script made (it is emptied). Its path shows in the pictures, so keep `R:\music-trainer`. Ports `--port` and 7895 must be free.

It makes all the demo content: eight short songs synthesized with numpy, with invented captions, lyrics, a few `.json` files and a rights file, and a finished 1200-step run `neon-lofi` (config, status with a random loss curve and the trainer's own learning-rate schedule, sample WAVs, placeholder checkpoints and exports, `train.log`). The Wizard and Train pictures show the wizard's own recipe for eight songs (800 steps), not the finished run's 1200.

The app can rent vast.ai machines, so it gets a made-up home folder, empty vast.ai state and machine list, a stand-in `vastai` that only fails, no token or key variables, and a dead proxy (port 7895). The Rent GPUs and Fleet tabs are never opened.

The Wizard's GPU line is made up (RTX 5090, 32 GB): a small launcher in `--work` replaces the app's GPU detection.

The launcher also writes `--work\audit.log` (files opened in the real home folder and in the demo folder, outside connections, programs started), and the script fails if the app reached outside.

Before each picture it stops if the page shows the user or computer name, a `Users` or `AppData` path, the folder behind the drive letter, or an error message.

It writes `01-monitor.png` (progress, loss chart and sample players, scrolled past the Run queue and "When all work is done" cards, so the page header is not in it), `02-dataset.png` (first song opened), `03-wizard.png` (the four steps and Create run), `04-train.png` (the Train page after Create run) and `05-monitor-light.png` (as 01). The run name on the Train page reads `neon-lofi-2`, because the demo run holds `neon-lofi`. The README set in `apps/rulz-music-trainer/docs/screenshots/` and the gallery in `catalog/music-trainer/screenshots/` are the same five files.

## rulz-llm-trainer (NiceGUI)

```bat
set CUDA_VISIBLE_DEVICES=-1
python -B tools\screenshots\hidden_desktop.py --log R:\llm-trainer.log -- python -B tools\screenshots\capture_llm_trainer.py --work R:\llm-trainer --out R:\out\llm-trainer --port 7893 --webui-python "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulzLlmTrainer\venv\Scripts\python.exe"
```

The script itself needs only Playwright, PyYAML and Chrome (headless, 1600 wide at scale 1). `--webui-python` names the Python with nicegui, torch and PyYAML; the default is the app's `.venv`, which a checkout may not have. `--work` is a new folder, or one an earlier run made. Its path shows in the pictures, so keep `R:\llm-trainer`. Ports `--port` and 7895 must be free. `--work` must be on NTFS (for the sparse file).

It makes all the demo content: a finished run `demo-qwen3-8b-chat` (one epoch, 75 steps) with complete placeholder checkpoints and an export, a shorter stopped run, the results of a data check, a fit estimate and a fit check, and one sparse stand-in file in the GGUF base cache.

The data check's report is not typed in: 214 made-up row lengths go through the app's own `SourceReport`, `assemble`, `step_plan` and `step_shape` (stdlib only), and the run's log uses the same step plan. The row lengths are scaled until one epoch takes 75 steps.

The fit estimate comes from the app's own `fitplan.estimate`, for Qwen3-8B's shape and the made-up card; only the measured fit is typed in.

The app gets a made-up home folder and a dead proxy, and its GPU detection is replaced by one made-up card (RTX 5060 Ti, 16 GB, the card the fit estimate was calibrated on). No training, data check or fit check is started.

`--work\audit.log` and the page checks are the same as for Music Trainer.

Traps: `os.truncate` writes zeros, so it fills a sparse file on disk (use `make_sparse` from `make_demo_gguf.py`). A checkpoint counts as complete only with all five of its files. Icon names are text in the page, so the page check hides icons before it reads. The learning rate is a copy of the trainer's cosine formula (`rulzllm.train` imports torch): check it when the schedule changes. A fit check gives advice only when a run does not fit.

It writes `01-monitor.png` (run, progress, memory, both loss charts, data; 1600 wide, ending just below the Data card), `02-data.png` (the data check from its figures down to "By source"), `03-train.png` (the fit estimate, the measured fit, Start training and Add to queue), `04-export.png` (checkpoint with Pin, exports and logits check, GGUF base cache) and `05-monitor-light.png` (as 01). The README set in `apps/rulz-llm-trainer/docs/screenshots/` and the gallery in `catalog/llm-trainer/screenshots/` are the same five files; `python tools/sync_catalog.py llm-trainer` copies the README and the pictures it names.

## workflow-to-bucket (FastAPI web page)

Needs the app's requirements, Python Playwright and Pillow in one Python. On Windows, with the workspace on `R:`:

```
python -B tools/screenshots/capture_workflow_to_bucket.py --root R:\web\wf
```

It gives the app a fresh user profile, Hugging Face home and cache under `--root`, a fake ComfyUI folder with sparse
model files, a made-up workflow and a made-up login (`demo-user`), and runs it in-process on port 7891.

The model sources are real public Hub search results (read-only, no token), so which repositories are picked can change;
the VAE is set to Upload from local. Nothing is written to Hugging Face.

It writes the model table, the custom node packs (`02-models-and-packs.png` starts at the "3. Models" card) and the
dry-run plan to `catalog/workflow-to-bucket/screenshots/` (`--out` for another folder).

## model-library (NiceGUI)

```bat
python -B capture_model_library.py --work R:\model-library --out R:\out\model-library --readme R:\out-readme\model-library
```

The script needs Python with Playwright (the `chrome` channel, headless). The web app is started from this checkout with
the launcher's Model Library venv (`--server-python` changes it) on port 8821. `--work` must be a new folder.

It gets a ComfyUI models folder, a Trainer output folder with one run record and an LLM folder, all small files with
real safetensors or GGUF headers that can't be loaded.

Settings, the holding folder and the user folders are inside it, and `RULZ_ML_TEST_ROOT` makes the app refuse anything
outside and never start WSL. The free space shown is made up.

So that the table's columns are whole, the folders have short labels (ComfyUI, Trainer, LLM Suite), `01`-`06` are taken
as at a browser zoom of 95 % (1280x800 pictures) and `07-new-look` (1270x800) with the new look's page size at 75 %.
The script stops if the Flags column (`01`, `07`) or the Delete button (`07`) is cut. It deletes one spare copy (so
Holding has an entry), saves `01-library` to `07-new-look` and the gallery's `01`-`04`, and stops the server.

## quantization-optimizer (local web page)

Windows only. Needs Python Playwright and Pillow. With the workspace on `R:`, from the suite's root:

```
python -B tools/screenshots/capture_quantization_optimizer.py --root R:\web-fix
```

It serves a copy of the app under `--root` on port 8871 (never the app's own 8765), with a fresh data folder and user
profile, empty keys and a fake ComfyUI folder.

The jobs are stand-ins that print the log lines of a real run: nothing is loaded, rented or downloaded. The graphics
card names are real. `01-jobs.png` and `03-jobs-light.png` show the same selected job, in the dark and the light theme.

It writes the four pictures to `catalog/quantization-optimizer/screenshots/` and the app's `docs/screenshots/`; then run
`python tools/sync_catalog.py quantization-optimizer`, and restore the catalog `README.md` if only its line endings
changed.

## trainer-optimizer (NiceGUI)

VENV is the Optimizer's `.venv`. Each `--data` folder must not exist yet. The old-look plan types
`R:\optimizer\demo\output` on the Runs tab, so use exactly that `--data` for it.

```
start "" VENV\python.exe -B tools\screenshots\capture_trainer_optimizer.py --data R:\optimizer\demo --port 8741
start "" chrome.exe --headless=new --disable-gpu --hide-scrollbars --remote-debugging-port=9461 --user-data-dir=R:\optimizer\chrome http://127.0.0.1:8741/
node tools\screenshots\cdp_capture.mjs tools\screenshots\trainer-optimizer.plan.json
rem stop both, then the new look with another new folder:
start "" VENV\python.exe -B tools\screenshots\capture_trainer_optimizer.py --data R:\optimizer\demo-new --port 8741 --new-look
rem headless Chrome as above, then:
node tools\screenshots\cdp_capture.mjs tools\screenshots\trainer-optimizer-new-look.plan.json
```

Everything shown is made up: drawn pictures with captions, finished runs, a clean copy of RulzTrainer from git, an
empty user profile and vast.ai home, and a made-up Claude Code path. Nothing is queued, trained or sent.
`02-export.png` starts at the "Open questions" card. Pictures land in `R:/out/trainer-optimizer`. Copy 01-07 to the
app's `docs/screenshots/` and `catalog/trainer-optimizer/screenshots/`, and `08-new-look.png` to the app's
`docs/screenshots/` only, then run `python tools/sync_catalog.py trainer-optimizer`.

## file-manager (Electron)

From the suite's root (Node 22+; `python` needs Pillow and numpy, `PYTHON` names another one; `npm ci` at the root gives
`node_modules\electron\dist\electron.exe`, or give another `electron.exe` as a third argument):

```bat
cd apps\rulz-file-manager
npm ci
npx electron-vite build
cd ..\..
node tools\screenshots\capture_file_manager.mjs R:\fm-work R:\final\file-manager
```

It saves `01-details`, `02-icons`, `03-search` and `04-light` (1440x900). The app's own main process and preload do not
run: `file-manager-main.cjs` opens the built page without a preload, so the page uses its own stand-in for
`window.files` (`src/renderer/src/fake.ts`).

Everything is made up (`C:\Users\Demo`, the drives and their free space, the files) and no real file can be listed,
copied or deleted. The dates count back from today.

The script changes two things in the stand-in from outside: the thumbnails in Pictures are drawn by
`make_demo_images.py`, and the search no longer reports an unreadable folder.

It opens the window through `hidden_desktop.py` (`SHOTS_DESKTOP` names the desktop), uses port 9351 and closes the app
at the end.

## rulz-studio (Electron)

RulZ Render. From the suite's root, with the same needs as file-manager (and the Windows font Arial Black):

```bat
cd apps\rulz-studio
npm ci
npx electron-vite build
cd ..\..
node tools\screenshots\capture_render.mjs R:\render-work R:\final\rulz-studio
```

It saves `01-detail-dark`, `02-create-dark` and `03-gallery-dark` (1344x841). The app's main process does not run:
`render-main.cjs` opens the built page without a preload, so the page uses its own stand-in for `window.studio`
(`src/renderer/src/dev/fakeStudio.ts`). No library, settings file or ComfyUI server is opened.

The script fills the stand-in from outside: six drawn pictures (`render_demo_pictures.py`: a travel poster and five
scenes), their prompts and settings, an Ideogram 4.6 recipe, two made-up idle cards and no jobs.

It opens the window through `hidden_desktop.py` (`SHOTS_DESKTOP` names the desktop) and uses port 9352. If the
stand-in's shape changes (`fake.state`, `library.mediaUrl`), the script stops with a message instead of saving a
picture.

## pose-match (PySide6)

```bat
python -B hidden_desktop.py -- "%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Pose and Body Match\.venv\Scripts\python.exe" -B capture_pose_match.py --work R:\pm --out R:\final --library R:\Pictures\Poses
```

Use the app's own Python (PySide6, numpy, Pillow). `--out` is a folder laid out like the repository: the pictures go
to `apps/RulZ-Pose-and-Body-Match/docs/images/` and `catalog/pose-match/screenshots/` below it.

`--library` is the folder for the "Poses" library, and the main window shows its path, so give one that may be seen
(without it the folder is below `--work`). It must be new or one the script made: the script marks it with
`rulz-demo-folder.txt`, and deletes and redraws only the PNG files in it.

The app runs from `apps/RulZ-Pose-and-Body-Match` with its real windows and real scoring, but **no pose model runs**.

The window is told it uses the NLF engine, so it shows that engine's label; behind it a stand-in answers with the joints
each demo picture was drawn from.

The graphics card (RTX 5090) is made up, and the library pictures are figures the script draws. For the main window and
the new look, the script analyses the library, closes the window and opens it again, so that no run summary with times
shows.

The default engine runner, `subprocess.Popen` and network connections stop the script. Nothing is copied to the
clipboard.

The script runs itself twice: at 100 % for the whole windows and at 200 % for the close-ups (search options, similar
poses, shortlist, batch).

Traps: the windows are never put on a screen (`WA_DontShowOnScreen`), because Windows limits a shown window to the
screen's size. The library's source list must name the drive letter, not the folder behind it; the script checks
that. The new look's narrow list shortens a long library path by whole folders and keeps the last name whole. The Settings dialog
is resized to the height its contents need.

## model-merger (Electron)

```bat
cd apps\rulz-model-merger
npm ci
npx electron-vite build
cd ..\..
node tools\screenshots\capture_model_merger.mjs R:\merger R:\out\merger
rem Only some of them:
node tools\screenshots\capture_model_merger.mjs R:\merger R:\out\merger --only 04,07
```

One run takes about two minutes and saves all 13 README and wiki pictures and the three gallery pictures (`01` to `03`,
the same as the README's) below `R:\out\merger`, under their paths in the repository, already optimized. There is no
picture `11`. `--only` goes through all the pages too and only saves fewer pictures. `python` needs Pillow and numpy.
Ports 9341 (or `--port`) and 8389 must be free.

The script starts `make_demo_merger.py` first.

That script fills `R:\merger\demo` with the app's own folder (settings, history, sweeps, a verification, a measurement
report), models and LoRAs that are only a header (sparse files: 11.5 GiB on the page, a few KB on the disk, so the drive
must be NTFS), drawn sample pictures and a stand-in ComfyUI: a small web server with an empty Python environment.

The app then runs on a desktop of its own, and the script presses its buttons over the DevTools port. Forms are filled
with **Reopen** on the History page, and the stand-in ComfyUI is started with the app's own **Start server** button.

No model, engine or real ComfyUI runs. The script writes a `preload.cjs` that is loaded before the app's code. It:

- gives the app the home and AppData folders in `R:\merger\demo` and leaves out the user's keys;
- answers `nvidia-smi` with two made-up cards (RAM and computer name come from `demo_machine_preload.cjs`);
- refuses every program except the demo's Python and PowerShell (the app looks up its server's process with it), and every
  connection except the one to port 8389. What it refused is printed at the end;
- shortens `R:\merger\demo\...` to `R:\...` on the pages and shows port 8389 as the app's usual 8288;
- answers a few of the page's questions from `stubs.json`: the engine check, the source file and the running job of
  `07`, the engine check of `08`, the finished jobs "of this session" of `04` to `06`, and the likeness check of `10`
  and `13`. The two notes of the engine check are read from the app's `src/main/quant/logic.ts`; the script stops when it
  does not find them there.

The report in `08` is the FLUX.2 Klein 9B one from the app's tests, without the folder and the card it was measured on.

That report is older than w6a8 and has no time for a whole step, so `make_demo_merger.py` makes both up: the w6a8 sizes
follow the engine's `formats.py`, the w6a8 error lies between int8 and nvfp4, its time is about 9% above int8, and the
step time is the sum of the layer times plus 17%.

When the tests get a report with w6a8, use that one and remove this part. The error budget of 0.2 gives a mix with 8, 6
and 4 cells; the script waits for a 6.

The numbers in `14` are those of the README's example under **Verifying**: change both together. `10` and `13` show the
same two picked cells side by side, once dark and once light. All merge models are bf16, so the check in `04` has no warning.

The finished jobs are made up. Compare their messages and numbers with the app's source when it changes: the number of
layers a LoRA merge checks (`src/main/loras/merge.ts`), the layer counts of a quantize run (`engine/mqo/build.py`) and the
estimated sizes in `07` (`engine/mqo/formats.py`).

Traps: the long pages are taken in a window as high as the page, so their pictures grow when a card is added. A picture is not
saved when the page still loads, shows a notice, or holds the user name in a path, the computer name or the real work folder.
