# RulZ Pose and Body Match

A standalone Windows desktop app that compares one input image with a set of reference images
and ranks the references by how closely the person's body pose and facing direction match the
person in the input image.

Status: version 0.1.0. Phases 1 to 3 of the build plan are done, and phase 4 adds the portable
build and the one-time model setup. NLF on an NVIDIA card is the default engine; RTMW3D-x on the
CPU can be chosen in Settings. The bake-off on a real test set has not been done yet. See
[PLAN.md](PLAN.md).

## Installing from source (RulZ AI Tools Suite launcher)

The RulZ AI Tools Suite launcher installs and starts this app from source on Windows. It needs
Python 3.12 or newer, and for the default engine (NLF) an NVIDIA card. The same three files work
by hand: double-click them in the app folder, in this order.

1. **`install.bat`** creates a private `.venv` in the app folder and installs the packages: the
   CUDA build of PyTorch (a download of about 3 GB), then PySide6, OpenCV, ONNX Runtime and the
   rest. It stops with a clear message if anything fails; running it again repairs or updates
   the install and keeps a PyTorch that is already there (a CUDA build of 2.9 to 2.15; 2.16 and
   newer do not work with the NLF engine).
2. **`Setup models.bat`** downloads the model files once into `models\` (about 1.01 GB in all).
   It lists each file with its source and size, shows the license notes, and asks before it
   downloads anything. Run it again later to fetch only what is missing.
3. **`start-windows.bat`** opens the window (no console window stays open).

The first analysis loads the model, which takes a while. Without an NVIDIA card, open Settings
(the gear button) and choose the engine **RTMW3D-x (CPU only)**.

## Getting the app folder

Build the portable folder from the repo root in PowerShell:

```powershell
.\build.ps1
```

The build uses the project's `.venv` with the packages already installed and installs nothing.
Run `.\build.ps1 -Test` to run the full test suite first and stop if any test fails. A build
takes about 7 to 10 minutes.

The result is `dist\RulZ Pose and Body Match\`, about 3.1 GB without the model files. Copy the
whole folder to move the app. A rebuild replaces everything in that folder except `models\`,
which is never deleted or changed.

Folder layout:

```text
RulZ Pose and Body Match\
  RulZ Pose and Body Match.exe   opens the app window
  posematch.exe                  console tool: engine worker, model setup, self-check, CLI
  Setup models.cmd               one-time setup for the model files
  _internal\                     Python runtime and bundled libraries
  models\                        model files (kept across rebuilds)
  licenses\                      license texts for bundled software
  README.md
  THIRD_PARTY_NOTICES.md
```

## Setting up the model files once

The built folder contains no model weights. Before the first analysis or search, double-click
`Setup models.cmd` in the app folder.

It checks `models\`, lists each missing or wrong file with its source and size, shows the
license notes, and asks before downloading. Every file is verified for exact size and SHA-256
before being put in place, and the person detector is unpacked from its zip (the zip is removed
afterwards).

Files downloaded (about 1.01 GB in all):

- **NLF pose model** (`models\nlf\nlf_l_multi_0.3.2.patch6.torchscript`): 549,527,206 bytes,
  from `github.com` (`isarandi/nlf` release `v0.3.2`).
- **RTMW3D-x pose model** (`models\rtmw3d-x\rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx`):
  369,330,857 bytes, from `huggingface.co` (`Soykaf/RTMW3D-x`).
- **Person detector** (`yolox_m_8xb8-300e_humanart-c2c7a14a.zip`, unpacked to `end2end.onnx`):
  94,223,081 bytes, from `download.openmmlab.com`.

For options, open PowerShell or cmd in the app folder and run `posematch.exe setup-models`
with them, for example:

```powershell
.\posematch.exe setup-models --check
```

(`Setup models.cmd` passes options on too, but its name has a space, so in PowerShell it has to
be typed as `& ".\Setup models.cmd" --check`.) The options:

- `--from "<folder>"` -- copy from an existing models folder with the same layout instead of
  downloading.
- `--check` -- only verify what is in `models\` (no network, no writes).
- `--engine nlf-l` or `--engine rtmw3d-x` -- set up only one engine's files.
- `--yes` -- skip the confirmation question.

Running setup again later only fetches files that are missing or wrong.

## Starting and using it

Double-click `RulZ Pose and Body Match.exe`.

1. **Make a library:** in the Library panel, click **New**, give the library a name, and add
   one or more reference folders or single files (**Add files**). The **Include subfolders**
   switch is on by default.
2. **Analyse it:** click **Analyse**. The first run takes a while depending on library size and
   engine. You can click **Stop** at any time and click **Analyse** again later to resume;
   unchanged files are skipped on later runs.
3. **Give an input image:** click **Browse**, click **Paste**, or drop an image onto the Input
   panel. If several people are found, click the person you want to match.
4. **Review the results:** matches appear best first. Use the **Pose** and **Facing** sliders
   to change how much each part counts (the list re-sorts immediately), toggle **Match mirrored
   poses**, or set a minimum score and top-N limit. Mirrored matches carry a **Mirrored** mark.
   Images that cannot be ranked appear under chips above the grid (**No person found**,
   **Not enough body visible**, **Could not read file**, and so on).
5. **Search for something else than the input shows:** click **Search options**. Everything in it
   is off at the start, and what you choose is remembered. **Reset options** puts it all back.
   - **Facing wanted** keeps the pose but looks for references that face another way: front,
     three-quarter, profile, back three-quarter or back. Left and right are the image's.
   - **Compare** leaves the arms, the legs or the head out of the score. A part stays on when too
     little of the input would be left to compare.
   - **Show only** hides results by the way they face, when the arms or legs are not in frame, or
     when fewer limbs were compared than you ask for. *In frame* means inside the picture; with the
     NLF engine a limb hidden behind something still counts.

![Search options](docs/images/search-options.png)
*Search options unfolded, taken with the built-in test engine and drawn stick figures.*

![Main window](docs/images/main-window.png)
*Main window showing a library, controls, and ranked results. Taken with the built-in test
engine (`FAKE` in the top bar) and drawn stick figures, not real photos and not a real pose
model.*

Using a match:

- **Compare view:** double-click a result (or select it and press Enter). It shows the input and
  the reference side by side with their skeletons, the scores, each limb's agreement, and which
  way each body faces. In a reference with several people, a click on another person scores that
  person instead; this is for the compare view only, and the list keeps using the most
  prominent person. A mirrored match is shown flipped (the "Show flipped" switch).

![Compare view](docs/images/compare-view.png)
*Compare view showing the input and reference skeletons, facing readouts, and per-limb scores.
Taken with the built-in test engine and drawn stick figures, not real photos and not a real
pose model.*

- **Into ComfyUI:** drag a result from the grid, or the reference from the compare view, onto
  ComfyUI's page. Or right-click it for Copy image, Copy path, Open folder, Save copy to a folder
  (remembered), and for a mirrored match Copy flipped image and Save flipped copy. A drag from the
  flipped view gives the flipped picture. Saving never overwrites: a name that is taken gets
  `-2`, `-3`. Flipped pictures a drag needs are kept under the data folder's `handover\` (the 10
  newest) and deleted when the app closes. The app never contacts ComfyUI and never changes a
  reference file.

## The new look (preview)

Version 0.2.0 adds the new RulZ look as a preview. Click **Try the new UI** in the top bar to
switch; the window changes at once and keeps everything: the input, the library, the results,
the sliders, an analysis that is running, and the loaded model. The choice is remembered.

- The app's controls move to a rail on the left: **Help**, the theme and **Settings** at its foot,
  and a ring with the progress while a library is being analysed.
- The header shows what the results hold, the engine and **Unload**.
- The sliders, the mirror switch and the two numbers sit in a bar over the results; the numbers
  have **-** and **+** buttons. **Remove library** is in the library's **...** menu.
- The compare view has a header with the file, the score, **Show flipped**, and **Copy image**,
  **Open folder** and **Save copy** buttons (the same actions as the right-click menu).
- **Settings** and **Help** open as panels on the right; Esc closes them. In Settings the
  engine, card and idle time still wait for **Apply**; **Light mode**, the **page size** (75% to
  110% in 5% steps, 90% by default) and **Back to the old UI** apply at once.
- Notes (for example "Copied the image") come up at the bottom right.

![The new look](docs/images/new-look.png)
*The new look at the default page size, taken with the built-in test engine and drawn stick
figures, not real photos and not a real pose model.*

The old look stays until the new one becomes the default (version 1.0.0); then the button
switches back to the old look for a while.

## Settings

Open Settings from the gear button in the top bar:

- **Engine and graphics card:** choose between **NLF (GPU)** and **RTMW3D-x (CPU only)**. NLF needs
  an NVIDIA card and uses only the card chosen; until you choose one, it uses the RTX 4060 Ti if
  the PC has it and otherwise the first NVIDIA card. RTMW3D-x runs on the CPU.
- **Unload time:** the model is loaded on the first search or analysis, not when the window
  opens, and is unloaded after the idle time set here (5 minutes by default). The power button
  in the top bar unloads it immediately.
- **Theme:** Dark or Light.
- **Clear saved results:** deletes the saved poses and thumbnails of every library, for every
  engine, after a question. Libraries keep their folders, and Analyse builds the results again.
  Your image files are not touched. It is not available while an analysis runs.

![Settings dialog](docs/images/settings.png)
*Settings dialog showing engine, graphics card, idle unload time, theme, and Clear saved
results. Taken during the same built-in test-engine session with drawn stick figures, not a
real pose model run.*

## Where things are kept

- **App data:** `%LOCALAPPDATA%\RulZ Pose and Body Match\` holds the library database
  (`library.sqlite`), thumbnails (`thumbs\`), `settings.json`, pasted input images (`inputs\`,
  deleted when the app closes), and flipped copies created for drags (`handover\`, keeping the
  10 newest and deleted when the app closes).
- **Model files:** `models\` inside the app folder.
- **Your reference images:** read-only. The app never changes, moves or deletes a reference
  image.

## If something goes wrong

- If a required model file is missing, the window names `Setup models.cmd` (`Setup models.bat`
  in a source install).
- To check that the app folder's bundled libraries load and that the engine worker starts
  (without using a GPU), run this in a PowerShell window in the app folder:

  ```powershell
  .\posematch.exe self-check
  ```

- Run `.\posematch.exe --help` in that folder to see the command-line commands and options.

## Licenses

The app's own code is under the MIT License (see [LICENSE](LICENSE); the RulZ name and logo are
excluded, see [LOGO-NOTICE.md](LOGO-NOTICE.md)). The model files are not part of it. The NLF
model file is released for noncommercial research use only, and the terms of the person detector
are not confirmed. Setup models shows these notes and asks before it downloads anything. You are
responsible for following the licenses of the model files you download.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list of model files,
bundled libraries, and their licenses.

## For developers

- Install from source with `install.bat`, then start the window with `start-windows.bat` or:

  ```powershell
  .\.venv\Scripts\python.exe -m posematch.ui
  ```

  Run-only options (not saved): `--engine nlf-l` or `--engine rtmw3d-x`,
  `--device "RTX 4060 Ti"` (a card by name, or `cpu`), `--theme dark|light`, and
  `--data-dir FOLDER`.
- Set up or check the repo's `models\` folder from source:
  `.\.venv\Scripts\python.exe -m posematch.modelfiles` (same `--from`, `--check`, `--engine`,
  `--yes` options, plus `--models-dir DIR`).
- Build the portable folder: `.\build.ps1` (or `.\build.ps1 -Test`).
- The shared joint format: [docs/joint-format.md](docs/joint-format.md).
- The scoring rules: [docs/scoring.md](docs/scoring.md).
- Facts for writing the engine adapters: [docs/engine-notes.md](docs/engine-notes.md).
- Run the tests from this folder with `.\.venv\Scripts\python.exe -m pytest -q` (or
  `python -m pytest -q`; `pip install -r requirements-dev.txt` adds pytest). They need Python 3.12
  with numpy, OpenCV, Pillow and pytest, and no GPU or model file. Every test run hides all GPUs first (`tests/conftest.py`). The NLF
  adapter's tests also need PyTorch and are skipped without it.
- Run the bake-off harness with `python -m tools.bakeoff --help`.
- The library and ranking commands: `python -m posematch --help` (`library add`, `library
  list`, `library remove`, `prune`, `index`, `rank`). They keep their data in
  `%LOCALAPPDATA%\RulZ Pose and Body Match\` unless `--data-dir` names another folder, and never
  write next to the images. The specification is [docs/library.md](docs/library.md).
- `index` and `rank` run the pose engine in a separate worker process, so a model crash only
  ends the worker and ending it frees the card's memory; `--device` takes a card name such as
  `"RTX 4060 Ti"` (or `cpu`). `--in-process` runs the engine inside the command instead, for
  debugging. The worker's protocol, which the app window uses, is in
  [docs/worker.md](docs/worker.md).
- The RTMW3D-x engine (`--engines rtmw3d-x` or `rtmw3d-x-flip`) needs two things that are not in
  the repo: the `rtmlib` package, installed into a project `.venv` without its listed
  requirements (see `requirements-rtmw3d.txt`), and two model files in the git-ignored `models/`
  folder. File names, sizes and checksums are in
  [docs/engine-notes.md](docs/engine-notes.md). The engine never downloads anything: a missing
  file is an error. It accepts only `--device cpu` for now.
- Tests that run the real model are skipped when `rtmlib` or the model files are missing. To run
  them: `.venv/Scripts/python.exe -m pytest -q`.
- The NLF engine (`--engines nlf-l`, or `nlf-l-aug5` for five averaged passes) needs PyTorch
  with CUDA, torchvision, an NVIDIA card and one model file in the git-ignored `models/nlf/`
  folder (name, size and checksum in [docs/engine-notes.md](docs/engine-notes.md)). It never
  downloads anything and cannot run on the CPU. Give it its card by name, next to the other
  engines' device: `--engine-device nlf-l="RTX 4060 Ti"`. It makes that card the only one the
  process can see and stops with an error if it cannot prove that. The model file is released
  for noncommercial research use.
- Tests that need a GPU are in `tests/test_nlf_gpu.py` and are skipped unless switched on with
  `POSEMATCH_GPU_TESTS=1` and `POSEMATCH_GPU_DEVICE="<card name>"`. They load a model onto that
  card.
- The window's code is in `posematch/ui/`; its tests in `tests/ui/` run without a display (Qt's
  offscreen platform) and with a fake engine, so they start no worker and load no model.
  `python tools/ui_gallery.py` renders every widget and a filled window in both themes to
  `_local/`. The look comes from the RulZ AI Tools design guide; the copy used and where it came
  from are in `posematch/ui/design/SOURCE.md`.
- Public test photos for local engine runs are listed in
  [docs/test-photos.md](docs/test-photos.md). The files themselves are in the git-ignored
  `testdata/` folder, not in the repo.
