# RulZ Pose and Body Match

A standalone Windows desktop app that compares one input image with a set of reference images
and ranks the references by how closely the person's body pose and facing direction match the
person in the input image.

![Main window](docs/images/main-window.png)
*Main window showing a library, controls, and ranked results. Taken with drawn figures and a
stand-in for the pose engine, not real photos. The engine and graphics card names are made
up.*

| Engine | Runs on | Note |
| --- | --- | --- |
| **NLF** (default) | An NVIDIA card | The model file is for noncommercial research use only |
| **RTMW3D-x** | The CPU | Choose it in Settings |

The bake-off (a comparison of the engines) on a real test set has not been done yet.

What each version changed is on the
[wiki page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Pose-Match).
[PLAN.md](PLAN.md) is the original build plan.

## Installing from source (RulZ AI Tools Suite launcher)

The RulZ AI Tools Suite launcher installs and starts this app from source on Windows. You need:

- **Python 3.12, 3.13 or 3.14.** Python 3.15 does not work yet.
- **An NVIDIA card** for the default engine (NLF). RTMW3D-x needs no card.
- About 3 GB of downloads for the packages and about 1.01 GB for the model files.

The same three files work by hand. Double-click them in the app folder, in this order:

1. **`install.bat`** installs the packages into a private `.venv` in the app folder.
2. **`Setup models.bat`** downloads the model files once into `models\`. It shows the license
   notes and asks first.
3. **`start-windows.bat`** opens the window (no console window stays open).

The first analysis loads the model, which takes a while. Without an NVIDIA card, open Settings
(the gear button) and choose the engine **RTMW3D-x (CPU only)**.

<details>
<summary>What install.bat does, and running it again</summary>

- It installs the CUDA build of PyTorch (a download of about 3 GB), then PySide6, OpenCV,
  ONNX Runtime and the rest.
- It stops with a clear message if anything fails.
- Running it again repairs or updates the install. It keeps a PyTorch that is already there if it
  is a CUDA build of 2.9 to 2.15; 2.16 and newer do not work with the NLF engine.
- A `.venv` made with a Python that does not work is built again.

</details>

## Setting up the model files once

No install contains model files. Before the first analysis or search, double-click the setup file
in the app folder:

| Install | File |
| --- | --- |
| From source (also through the launcher) | `Setup models.bat` |
| Portable folder | `Setup models.cmd` |

It lists each missing or wrong file with its source and size, shows the license notes, and asks
before it downloads anything. Run it again later to fetch only files that are missing or wrong.

<details>
<summary>The files it downloads, and how they are checked</summary>

About 1.01 GB in all:

| File | Size | From |
| --- | --- | --- |
| **NLF pose model:** `models\nlf\nlf_l_multi_0.3.2.patch6.torchscript` | 549,527,206 bytes | `github.com` (`isarandi/nlf` release `v0.3.2`) |
| **RTMW3D-x pose model:** `models\rtmw3d-x\rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | 369,330,857 bytes | `huggingface.co` (`Soykaf/RTMW3D-x`) |
| **Person detector:** `yolox_m_8xb8-300e_humanart-c2c7a14a.zip`, unpacked to `end2end.onnx` | 94,223,081 bytes | `download.openmmlab.com` |

Every file is checked for its exact size and SHA-256 before it is put in place. The person
detector is unpacked from its zip, and the zip is removed afterwards.

</details>

<details>
<summary>Setup options (check only, copy from a folder, one engine)</summary>

| Option | What it does |
| --- | --- |
| `--from "<folder>"` | Copy from an existing models folder with the same layout instead of downloading |
| `--check` | Only verify what is in `models\` (no network, no writes) |
| `--engine nlf-l` or `--engine rtmw3d-x` | Set up only one engine's files |
| `--yes` | Skip the confirmation question |

Open PowerShell in the app folder. In a source install:

```powershell
& ".\Setup models.bat" --check
```

In the portable folder:

```powershell
.\posematch.exe setup-models --check
```

`Setup models.cmd` passes options on too. Its name has a space, so in PowerShell it has to be
typed as `& ".\Setup models.cmd" --check`.

</details>

## Starting and using it

Click **Launch** in the launcher, or double-click `start-windows.bat` (source install) or
`RulZ Pose and Body Match.exe` (portable folder).

1. **Make a library:** in the Library panel, click **New**, give the library a name, and add
   reference folders or single files (**Add files**).
2. **Analyse it:** click **Analyse**. You can click **Stop** at any time.
3. **Give an input image:** click **Browse**, click **Paste**, or drop an image onto the Input
   panel. If several people are found, click the person you want to match, or press Tab until the
   picture is outlined and use the Left and Right keys.
4. **Review the results:** matches appear best first. Double-click one to compare, or drag it
   into ComfyUI.

<details>
<summary>More about libraries and Analyse</summary>

- **Include subfolders** is on by default.
- A new library needs a name that is not in use. To add folders to a library you have, select it
  and click **Add**.
- **New images:** the panel says how many images are new or changed since the last **Analyse**, for
  example *12 new images, 3 changed*. It looks when you choose a library and when you come back to the
  window (at most once a minute), and never analyses by itself. A folder or drive it cannot read is
  named under the button. **Look for new images** in Settings turns this off.
- The first run takes a while, depending on library size and engine. After **Stop**, click
  **Analyse** again to resume. Unchanged files are skipped on later runs.
- **A folder that cannot be read** (for example a protected one on a drive) is skipped, and the
  images that were found are added. Files no longer seen are kept, and the window says so.
- **A file that cannot be read for a moment** (for example locked by another program) is listed under
  **Engine error** with the reason and tried again at the next **Analyse**. A damaged file is tried
  again only once it changes.
- **Images on a drive that is gone** are listed under **File not found**. Once the drive is back, the
  next **Analyse** takes the ones it missed.
- The app does not add its own thumbnails, flipped copies and pasted images to a library.

</details>

<details>
<summary>Changing what the results show</summary>

- The **Pose** and **Facing** sliders change how much each part counts. The list re-sorts
  immediately.
- **Match mirrored poses** can be switched on or off. Mirrored matches carry a **Mirrored** mark.
- You can set a minimum score and a top-N limit.
- Images that cannot be ranked appear under chips above the grid (**No person found**,
  **Not enough body visible**, **Could not read file**, and so on).

</details>

### Search options

Click **Search options** by the sliders to search for something else than the input shows. Everything
in it is off at the start, and your choices are remembered. **Reset options** puts it all back.

![Search options](docs/images/search-options.png)
*Search options opened and **Check everyone in a photo** on, taken with drawn figures and a stand-in for the pose engine. The engine name is made up.*

<details>
<summary>What the search options do</summary>

- **Facing wanted** keeps the pose but looks for references that face another way: front,
  three-quarter, profile, back three-quarter or back. Left and right are the image's.
- **Compare** leaves the arms, the legs or the head out of the score. A part stays on when too little
  of the input would be left to compare.
- **Check everyone in a photo** ranks each picture by the best matching person in it, not only the main
  one. A result matched by someone else says *Person 2 of 3* and outlines them. People much smaller
  than the main person (under a quarter of their size) are skipped. ComfyUI still gets the whole
  picture.
- **Show only** hides results by the way they face, when the arms or legs are not in frame, or when
  fewer limbs were compared than you ask for. *In frame* means inside the picture; with the NLF engine
  a limb hidden behind something still counts.
- In a small window the opened options take the place of the sliders until you close them.

</details>

### Group similar poses

Photos of a burst fill the results with nearly the same pose. Switch on **Group similar poses** in
**Search options** to see each of them once: the best one, with a **+4** badge when it stands for four
more. Click the badge, or press Space, to see them all, and **Back** or Esc to return.

![Similar poses grouped](docs/images/similar-poses.png)
*Similar poses grouped, taken with drawn figures and a stand-in for the pose engine.*

<details>
<summary>How grouping works</summary>

- Two pictures share a tile when the pose is nearly the same, no arm, leg or the head is far off, and
  both face the same way.
- **Similar** (50 to 100, 85 at the start) sets how alike they must be. Higher asks for more.
- **Show top** counts tiles, and only the first 500 results are grouped.
- Copy, save, drag, pin and hide act only on the tiles you selected, never on the ones behind a badge.
  Hide a group's tile and the next best takes its place. **Select all similar** (right-click) opens a
  group with everything in it selected.
- A picture that shows both hips never shares a tile with one that does not. A turned head or a wrist
  that cannot be seen may still be grouped with a different one.

</details>

### Pin, hide and save several

Right-click a result to **Pin** or **Hide** it, or press P or H. Select several with Ctrl+click or
Shift+click to pin, hide or save copies of all of them at once.

![Pinned and used results](docs/images/shortlist.png)
*Pinned and used results, two of them selected, taken with drawn figures and a stand-in for the pose engine.*

<details>
<summary>What the marks do</summary>

- **Pinned** results have a pin and also show under the **Pinned** chip.
- **Hidden** pictures leave the matches. The **Hidden** chip shows them, and **Show again** brings one
  back.
- A check marks a picture you have copied, saved or dragged out. **Clear used mark** and **Clear all
  used marks** take it away.
- **Save N copies** saves mirrored matches flipped, unless you switch off **Save mirrored ones
  flipped** in that menu. **Stop saving** ends a long save after the file it is writing.
- Marks belong to the picture, in every library, and stay when you clear the saved results or remove a
  library. A picture that was moved or renamed has none. They are kept in `marks.json` in the data
  folder; the pictures themselves are never changed.

</details>

### Match many images at once

Click **Batch** on the input, or drop several images on the app. Choose how many matches each image gets
and press **Start**. Each image gets a row with its best matches.

![The Batch window](docs/images/batch-window.png)
*A finished batch with one match left out, taken with drawn figures and a stand-in for the pose engine. The engine name is made up.*

Every match starts picked. Click the ones you do not want, then press **Save picks**.

<details>
<summary>How a batch works</summary>

- It uses the main window's library, sliders and options as they are when you press **Start**, also
  **Group similar poses** and hidden pictures. Later changes do not reach a batch that is running.
- When an image shows several people, **Person 1 of 2** under it chooses who is matched. That row is then
  matched again and all of its matches are picked.
- Double-click a match, or press Enter, to compare it.
- An image without a person, or one that cannot be read, says so in its row; the others go on. **Stop**
  ends the batch after the image it is at and keeps the finished rows.
- You can close the Batch window and search as usual meanwhile. Analysing, clearing saved results and
  changing libraries are off until the batch ends. Closing the app during a batch asks first: it stops the batch,
  and matches you have not saved are lost.
- Once a batch has ended, closing the app, **Start again** and **Clear** ask first while there are picked matches
  you have not saved.
- **Save picks** names each copy after its input, the match's number and the reference, for example
  `portrait__1__pose_04.png`. Nothing is overwritten. Mirrored matches are saved flipped, unless you
  switch that off.
- **Start again** matches every image anew and picks every match.

</details>

### Compare view

Double-click a result, or select it and press Enter. You see the input and the reference side by
side with their skeletons and scores.

![Compare view](docs/images/compare-view.png)
*Compare view showing the input and reference skeletons, facing readouts, and per-limb scores.
Taken with drawn figures and a stand-in for the pose engine, not real photos.*

<details>
<summary>What the compare view shows</summary>

- The scores, each limb's agreement, and which way each body faces.
- It opens on the person the list matched, and follows when a slider makes another person win. In a
  reference with several people, a click on another person (or Left and Right, once Tab has reached
  the picture) scores that person instead and keeps them until you open another result. This is for
  the compare view only; the list does not change.
- A mirrored match is shown flipped (the **Show flipped** switch).

</details>

### Into ComfyUI

Drag a result from the grid, or the reference from the compare view, onto ComfyUI's page. Or
right-click it to copy or save it, or its **pose skeleton** for ControlNet. The app never contacts ComfyUI and never changes a reference
file.

<details>
<summary>Right-click actions, flipped copies and file names</summary>

- Right-click (in the compare view also the Menu key, once Tab has reached the picture) offers
  **Copy image**, **Copy path**, **Open folder** and **Save copy** to a folder (remembered).
  For a mirrored match there are also **Copy flipped image** and **Save flipped copy**.
- **Pose skeleton** in that menu copies or saves the OpenPose picture that ControlNet reads, of the
  matched person only (in the compare view, the person you picked there), as `<name>-pose.png`. A
  mirrored match also offers it flipped. In the compare view a right-click on the input offers the
  input's skeleton. It has no hands and no face, and a hidden limb is the model's guess.
- A drag from the flipped view gives the flipped picture.
- Saving never overwrites: a name that is taken gets `-2`, `-3`.
- Flipped pictures a drag needs are kept under the data folder's `handover\` (the 10 newest) and
  deleted when the app closes.

</details>

## The new look (preview)

Click **Try the new UI** in the top bar to switch to the new RulZ look, a preview since version
0.2.0. The window changes at once and the choice is remembered. **Back to the old UI** in its
Settings returns.

![The new look](docs/images/new-look.png)
*The new look at the default page size, taken with drawn figures and a stand-in for the pose
engine, not real photos. The engine and graphics card names are made up.*

<details>
<summary>What is different in the new look</summary>

- **Switching keeps everything:** the input, the library, the results, the sliders, an analysis
  that is running, and the loaded model.
- **Rail on the left:** **Help**, the theme and **Settings** at its foot, and a ring with the
  progress while a library is being analysed.
- **Header:** what the results hold, the engine and **Unload**.
- **Bar over the results:** the sliders, the mirror switch and the two numbers, which have **-**
  and **+** buttons.
- **Remove library** is in the library's **...** menu.
- **Compare view:** a header with the file, the score, **Show flipped**, and **Copy image**,
  **Open folder** and **Save copy** buttons (the same actions as the right-click menu).
- **Settings** and **Help** open as panels on the right; Esc closes them. The engine, card and
  idle time still wait for **Apply**. **Light mode**, the **page size** (75% to 110% in 5% steps,
  90% by default) and **Back to the old UI** apply at once.
- **Notes** (for example "Copied the image") come up at the bottom right.

The old look stays until the new one becomes the default (version 1.0.0); then the button
switches back to the old look for a while.

</details>

## Settings

Open Settings from the gear button (in the top bar, or at the foot of the left rail in the new
look).

| Setting | What it does |
| --- | --- |
| **Engine and graphics card** | **NLF (GPU)** needs an NVIDIA card and uses only the card chosen. **RTMW3D-x (CPU only)** runs on the CPU |
| **Unload time** | Unloads the model after this idle time (5 minutes by default) |
| **Theme** | Dark or Light (the **Light mode** switch in the new look) |
| **Look for new images** | Counts new and changed images of the chosen library (on by default). Turn it off if a library is on a slow drive |
| **Clear saved results** | Deletes the saved poses and thumbnails of every library, for every engine, after a question |

**Clear saved results** never touches your image files.

![Settings dialog](docs/images/settings.png)
*Settings dialog showing engine, graphics card, idle unload time, theme, Look for new images,
and Clear saved results. Taken with a stand-in for the pose engine; the engine and graphics
card names are made up.*

<details>
<summary>More about the card, unloading and clearing</summary>

- **Card:** until you choose one, NLF uses the RTX 4060 Ti if the PC has it and otherwise the
  first NVIDIA card.
- **Loading:** the model is loaded on the first search or analysis, not when the window opens.
- **Unloading now:** the power button in the top bar (**Unload** in the new look's header) unloads
  the model immediately.
- **Clear saved results:** libraries keep their folders, and Analyse builds the results again. It
  is not available while an analysis runs.

</details>

## Where things are kept

Your reference images are read-only: the app never changes, moves or deletes one. The model files
are in `models\` inside the app folder.

Everything else is in the data folder, `%LOCALAPPDATA%\RulZ Pose and Body Match\`:

| Name | What it holds |
| --- | --- |
| `library.sqlite` | The library database |
| `thumbs\` | Thumbnails |
| `settings.json` | Settings |
| `marks.json` | Pinned, hidden and used marks |
| `marks.json.corrupt-<time>` | A copy of a marks file that was damaged |
| `settings.json.corrupt-<time>` | A copy of a settings file that was damaged, kept when the defaults were used |
| `logs\errors.log` | Unexpected errors. Above 1 MB the old log moves to `errors.log.1` |
| `inputs\` | Pasted input images, deleted when the app closes |
| `handover\` | Flipped copies made for drags: the 10 newest, deleted when the app closes |

## If something goes wrong

| Problem | What to do |
| --- | --- |
| The app does not start | It shows a message and writes the error to `logs\errors.log` in the data folder. If the install is not complete, run `install.bat` again |
| Another unexpected error | Look in `%LOCALAPPDATA%\RulZ Pose and Body Match\logs\errors.log` |
| A model file is missing | Run `Setup models.bat` (`Setup models.cmd` in the portable folder), then choose the image again or press **Analyse** |
| A good photo is under **Could not read file** | If it does not come back after another **Analyse**, use **Clear saved results** and analyse again |

<details>
<summary>Checking the portable folder, and command help</summary>

**Portable folder only.** This checks that the bundled libraries load and that the engine worker
starts, without using a GPU. Run it in a PowerShell window in the app folder:

```powershell
.\posematch.exe self-check
```

`.\posematch.exe --help` shows the library and ranking commands. `setup-models` and `self-check`
are not in that list; `.\posematch.exe setup-models --help` shows the setup options.

In a source install, `.\.venv\Scripts\python.exe -m posematch --help` shows the same library and
ranking commands. There is no self-check there.

</details>

## Licenses

- **The app's own code** is under the MIT License (see [LICENSE](LICENSE)). The RulZ name and logo
  are excluded (see [LOGO-NOTICE.md](LOGO-NOTICE.md)).
- **The model files** are not part of it. The NLF model file is released for **noncommercial
  research use only**, and the terms of the person detector are **not confirmed**.
- Setup models shows these notes and asks before it downloads anything. You are responsible for
  following the licenses of the model files you download.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full list of model files,
bundled libraries, and their licenses.

## Getting the app folder

You only need this to build the portable folder, which runs without an installed Python. The full
version of this README, with its pictures and linked pages, is
[on GitHub](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Pose-and-Body-Match/README.md).

1. Run `install.bat` first. The build uses its `.venv` and installs nothing itself.
2. In PowerShell in the app folder (the one with `build.ps1`), install the build tool once:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install pyinstaller
   ```

3. Build:

   ```powershell
   .\build.ps1
   ```

The result is `dist\RulZ Pose and Body Match\`. Copy the whole folder to move the app.

<details>
<summary>Testing first, build time, rebuilding and the folder layout</summary>

- `.\build.ps1 -Test` runs the full test suite first and stops if any test fails. It needs pytest:
  `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`.
- A build takes about 7 to 10 minutes. The folder is about 3.1 GB without the model files.
- A rebuild replaces everything in that folder except `models\`, which is never deleted or
  changed.

```text
RulZ Pose and Body Match\
  RulZ Pose and Body Match.exe   opens the app window
  posematch.exe                  console tool: engine worker, model setup, self-check, CLI
  Setup models.cmd               one-time setup for the model files
  _internal\                     Python runtime and bundled libraries
  models\                        model files (kept across rebuilds)
  licenses\                      license texts for bundled software
  README.md
  LICENSE                        the app's own license (MIT)
  LOGO-NOTICE.md                 terms of the RulZ name and logo
  THIRD_PARTY_NOTICES.md
```

</details>

## For developers

Install from source with `install.bat`, then start the window with `start-windows.bat` or:

```powershell
.\.venv\Scripts\python.exe -m posematch.ui
```

**Mind the card:** the GPU tests load a model onto it. They are off unless you switch them on.

| Document | What it covers |
| --- | --- |
| [docs/library.md](docs/library.md) | Libraries, saved results and the command line |
| [docs/worker.md](docs/worker.md) | The engine worker and its protocol, which the window uses |
| [docs/joint-format.md](docs/joint-format.md) | The shared joint format |
| [docs/scoring.md](docs/scoring.md) | The scoring rules |
| [docs/engine-notes.md](docs/engine-notes.md) | Facts for writing the engine adapters, model checksums |
| [docs/new-ui-plan.md](docs/new-ui-plan.md) | The plan for the new look |
| [docs/test-photos.md](docs/test-photos.md) | Public test photos for local engine runs |

<details>
<summary>Window and model setup options</summary>

Options of `python -m posematch.ui`, for that run only (not saved):

| Option | What it does |
| --- | --- |
| `--engine nlf-l` or `--engine rtmw3d-x` | The engine |
| `--device "RTX 4060 Ti"` | A card by name, or `cpu` |
| `--theme dark` or `--theme light` | The theme |
| `--data-dir FOLDER` | Another data folder |

Set up or check the repo's `models\` folder from source with
`.\.venv\Scripts\python.exe -m posematch.modelfiles`. It has the same `--from`, `--check`,
`--engine` and `--yes` options, plus `--models-dir DIR`.

</details>

<details>
<summary>Command line</summary>

`python -m posematch --help` lists the library and ranking commands: `library add`,
`library list`, `library remove`, `prune`, `index` and `rank`. The specification is
[docs/library.md](docs/library.md).

- They keep their data in `%LOCALAPPDATA%\RulZ Pose and Body Match\` unless `--data-dir` names
  another folder, and never write next to the images. An empty `--data-dir` is refused.
- `prune` deletes saved data that no library uses any more, and only the app's own files.
- `index` and `rank` take `--engine` and `--device`. The device is `cpu` unless you name a card,
  such as `--device "RTX 4060 Ti"`.
- Both run the pose engine in a separate worker process, so a model crash only ends the worker, and
  ending it frees the card's memory. `--in-process` runs the engine inside the command instead, for
  debugging.

The bake-off harness is a separate command: `python -m tools.bakeoff --help`. It takes `--engines`,
and `--engine-device NAME=DEVICE` for the device of one engine.

</details>

<details>
<summary>Engines</summary>

File names, sizes and checksums of the model files are in
[docs/engine-notes.md](docs/engine-notes.md). `Setup models.bat` fetches the files into the
git-ignored `models/` folder. The engines never download anything: a missing file is an error.

**RTMW3D-x**

- Names: `rtmw3d-x` or `rtmw3d-x-flip`, for `--engine` (`index`, `rank`) and `--engines` (bake-off).
- It needs two model files and the `rtmlib` package, which `install.bat` installs without its
  listed requirements (see `requirements-rtmw3d.txt`).
- It accepts only `--device cpu` for now.

**NLF**

- Names: `nlf-l`, or `nlf-l-aug5` for five averaged passes.
- It needs PyTorch with CUDA, torchvision, an NVIDIA card and one model file in `models/nlf/`. It
  cannot run on the CPU.
- Give it its card by name: `--device "RTX 4060 Ti"` for `index` and `rank`, or
  `--engine-device nlf-l="RTX 4060 Ti"` in the bake-off harness, next to the other engines' device.
- It makes that card the only one the process can see and stops with an error if it cannot prove
  that.
- The model file is released for noncommercial research use.

</details>

<details>
<summary>Tests</summary>

Run them from this folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

- They need Python 3.12, 3.13 or 3.14 with the packages of `requirements.txt` and pytest, and no
  GPU or model file. `pip install -r requirements-dev.txt` installs both, except PyTorch and
  `rtmlib`.
- Every test run hides all GPUs first (`tests/conftest.py`).
- The NLF adapter's tests need PyTorch and are skipped without it. Tests that run the real RTMW3D-x
  model are skipped when `rtmlib` or the model files are missing.
- Tests that need a GPU are in `tests/test_nlf_gpu.py`. They are skipped unless switched on with
  `POSEMATCH_GPU_TESTS=1` and `POSEMATCH_GPU_DEVICE="<card name>"`. They load a model onto that
  card.
- The public test photos are listed in [docs/test-photos.md](docs/test-photos.md). The files
  themselves are in the git-ignored `testdata/` folder, not in the repo.

</details>

<details>
<summary>The window's code</summary>

- The code is in `posematch/ui/`. Its tests in `tests/ui/` run without a display (Qt's offscreen
  platform) and with a fake engine, so they start no worker and load no model.
- `python tools/ui_gallery.py` renders every widget and a filled window in both themes to
  `_local/`.
- The look comes from the RulZ AI Tools design guide. The copy used and where it came from are in
  `posematch/ui/design/SOURCE.md`.

</details>
