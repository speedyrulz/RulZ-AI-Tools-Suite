# RulZ Pose and Body Match

Compares one input image with a library of reference images and ranks the references by how closely the person's
body pose and facing direction match the person in the input.

The best matches come first. A compare view shows the two people side by side with their skeletons, and a match can be
dragged straight onto ComfyUI's page.

![Main window](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/pose-match/screenshots/01-main-window.png)

*Taken with drawn figures and a stand-in for the pose engine, not real photos. The engine and graphics card names are made up.*

**On this page:** [Recent versions](#recent-versions) · [Getting started](#getting-started) · [Using it](#using-it) ·
[The new look](#the-new-look-preview) · [Engines](#engines-and-graphics-cards) · [Model licenses](#model-licenses) ·
[Where things are kept](#where-things-are-kept) · [If something goes wrong](#if-something-goes-wrong)

## Recent versions

**0.9.6**: in the new look the left column is no longer cut off in a small window, and a long folder path in the library is
shortened by whole folders, so the name of the last one stays readable.

**0.9.5**: quitting asks first when a batch has ended and you have not saved its picks, and so do **Start again** and
**Clear** in the Batch window. Nothing is asked when everything you picked has been saved.

**0.9.4**: fixes from an audit of the screens. The app asks before quitting while a batch is running, because the
matches you have not saved would be lost.

In a small window the left column scrolls instead of drawing controls over each other, and the new look shows
**Analyse** without scrolling. The keyboard goes along when **Analyse** turns into **Stop** and back, and lists show
where you are.

Messages about unreadable files, new libraries and removed folders are plainer, and screen readers hear what each result
and batch row shows.

**0.9.3**: a new install downloads about 175 MB less and takes about 460 MB less disk space, because parts of Qt that the
app never used are left out. A copy you already have keeps what it has.

<details>
<summary>Versions 0.3.7 to 0.9.2</summary>

**0.9.2**: fixes from an audit of the screens. The input picture and the pictures in the compare view work with the
keyboard: Tab to the picture, then Left and Right choose the person, and the Menu key opens the right-click menu in the
compare view. Enter presses the button you are on, and Tab no longer gets stuck in lists.

**0.9.1**: fixes from an audit.

- The **Batch** window stays fast with long lists, and matching against a big library does less work for the same matches.
- With a library on a network drive or slow disk, **Stop**, a new search, switching libraries and closing are answered within
  about half a second.
- An input picture that was replaced under the same name shows the new picture.

**0.9.0**: the **Batch** window matches many images at once.

- Click **Batch** on the input, or drop several images. Before, only the first of several dropped images was used.
- Each image gets a row with its best matches (1 to 10, 3 at the start). Click a match to leave it out.
- **Save picks** copies the picked matches into a folder, named after their input image.
- You can go on searching in the main window while a batch runs.

**0.8.0**: **Group similar poses**, a switch in **Search options**. It is off at the start, and the results are then the
same as before.

- On, nearly the same poses (a burst, for example) share one tile: the best one, with a **+4** badge when it stands for
  four more.
- Click the badge or press Space to see them all. **Back** or Esc returns to where you were.
- The **Similar** slider sets how alike they must be, and **Show top** then counts tiles.

**0.7.0**: pin, hide and save several results.

- **Pin** and **Hide**: right-click a result, or press P or H. The **Pinned** and **Hidden** chips show the marked pictures,
  and hidden ones leave the matches.
- A check marks a picture you have copied, saved or dragged out.
- Select several results with Ctrl+click, Shift+click or Ctrl+A to pin, hide or save copies of all of them. Mirrored
  matches are saved flipped, which can be switched off.
- Marks belong to the picture, in every library, and stay when you clear the saved results or remove a library.

**0.6.0**: **Check everyone in a photo**, a switch in **Search options**. It is off at the start, and the results are then
the same as before.

- On, a picture is ranked by the best matching person in it. Before, only the main person was compared.
- A result matched by someone else says *Person 2 of 3* and outlines that person.
- The compare view opens on the matched person and follows when a slider makes another one win. A person you click there
  stays.
- The pose skeleton is of the matched person.

**0.5.0**: a notice for new images, and pose skeletons for ControlNet.

- **New images**: the Library panel says how many images are new or changed since the last **Analyse**, for example *12
  new images, 3 changed*. A folder or drive that cannot be read is named, and nothing is analysed by itself. **Look for
  new images** in Settings turns it off.
- **Pose skeleton**: right-click a result, or the input or the reference in the compare view, to copy or save the OpenPose
  picture that ControlNet reads. A mirrored match also offers it flipped.
- The old look's Settings window is tall enough for its text.

**0.4.0**: **Search options**, a new button by the sliders. Everything in it is off at the start, and the results are then
the same as before.

- **Facing wanted** looks for your input's pose from another side, for example in profile or from behind.
- **Compare** leaves the arms, the legs or the head out of the score.
- **Show only** keeps the results that face a chosen way, have the arms or legs in frame, or had enough limbs to compare.
- The compare view follows the same choices.

**0.3.10**: the license notices of the Lucide icons are complete, with the right years and the MIT notice for the parts
from Feather. The app itself is unchanged.

**0.3.9**: after a graphics driver reset or another CUDA failure, the next image or **Analyse** starts the engine
again. Before, every image failed until you pressed **Unload** or restarted the app.

**0.3.8**: fixes from an audit.

- **Library**
  - A folder that cannot be read completely, such as a whole drive or Documents, now adds the images that were found.
    Nothing is removed, and the window says what was skipped.
  - A photo that was locked, offline or on a dropped network drive is tried again at the next **Analyse**. One saved
    as unreadable by an older version stays so until the file changes or you use **Clear saved results**.
  - A thumbnail that cannot be written no longer ends the analysis.
  - The app no longer analyses its own thumbnails, flipped copies and pasted images.
  - A damaged library database gives a message that names the file and what to do.
  - Files of another type with an image name, such as PostScript named `.jpg`, are refused.
- **Window**
  - The results no longer stay on *Reading the library…* or *Analysing the input image…* during an analysis.
  - New look: long file and library names no longer push buttons out of view.
  - **New** with a name that is in use says so instead of adding to that library.
  - Clearer messages: why a save, copy or flip failed, that a dropped folder is a folder, that a file is missing, and
    how to try again after the engine could not be loaded.
  - An error about one library goes away when you choose another.
  - The groups over the results read **Not analysed yet** and **Engine error**, without a command-line step.
  - A right-click on a result no longer waits for a **Save copy** folder that is offline.
  - **Open folder** and the graphics card check start only Windows' and NVIDIA's own programs.
- **Setup**
  - The installer takes Python 3.12, 3.13 or 3.14, and builds a `.venv` made with another Python again. Python 3.15
    failed after the 3 GB download.
  - An app that cannot start shows a message and writes the error to `logs\errors.log`. Before, nothing appeared.
  - The portable folder contains the app's license and logo notice, and building it works again with the newest
    torchvision.
- **Command line**
  - `prune` deletes only the app's own files, also when `--data-dir` names a wrong folder.
  - An empty `--data-dir` is refused instead of using the normal data folder.
  - `rank` refuses weights that are too large instead of ignoring the pose.

**0.3.7**: NLF-L needs less graphics memory, with the same results.

- The parts of the model that the app never uses are let go of after loading (about 160 MiB).
- Spare memory is given back after each image: while the model waits, PyTorch keeps about 450 MiB instead of up to
  1,100 MiB (measured on an RTX 5060 Ti; the driver's own share comes on top).

</details>

<details>
<summary>Older versions (0.1.0 to 0.3.6)</summary>

- **0.3.6**: Less memory, with the same results.
  - **Photos**: opening, previewing or analysing a 24 MP photo needs 25% less memory at its peak, 45% less when the
    photo is stored sideways, and 70% less for a transparent PNG.
  - **Large libraries**: loading 100,000 saved results needs half the memory, and ranking them needs far less.
  - **Compare**: the flipped copy of a mirrored match is made after its picture is shown, not at the same time.
  - **Command line**: `rank` ends the engine, which frees the graphics card, before it ranks.
- **0.3.5**: Less waiting, with the same results.
  - **Network drives**: a library whose images are on a slow drive opens and is scanned many times faster, because its
    files are looked at 16 at a time.
  - **Removing a library**, **switching the engine or card** and **Unload now** no longer freeze the window: they go
    on in the background.
  - **NLF-L** starts a little faster: the graphics card is looked up once instead of twice.
- **0.3.4**
  - Analysing a library with NLF-L is about 25% faster, with the same saved poses: the next image is read while the
    graphics card works on the current one (190 instead of 255 ms per 12 MP photo on an RTX 3060).
  - RTMW3D-x already uses the whole processor and is unchanged.
- **0.3.3**: Faster, with the same scores.
  - **Adding files**: picking thousands of files for a library no longer freezes the window (0.04 instead of 11
    seconds for 5,000 files on the test machine).
  - **Pasting**: a pasted 12 MP photo is ready 3 to 5 times faster.
  - **Large libraries**: matching a new image or another person against 20,000 images takes about 30% less time, and
    its saved results are read about 25% faster.
- **0.3.2**: Less work and less memory, with the same scores.
  - **Sliders**: moving a weight slider in a large library is several times faster (30 instead of 160 ms for 20,000
    images on the test machine).
  - **Memory**: images that fail in the engine no longer stay in memory during a long analysis, and the window lets go
    of old results, previews and folder pickers.
  - **Settings**: changing only the idle minutes keeps the loaded model, a running analysis and the results.
  - **Library**: opening a large library is faster, and analysing one with no new files no longer rewrites its
    database entries.
  - A closed compare window is no longer scored in the background.
- **0.3.1**: Fixes from an audit.
  - **Images**: 16-bit grey images no longer turn white, a transparent colour becomes white in every kind of PNG, a
    photo with a damaged EXIF entry and HEIC photos named `.jpg` can be read. An image that was already saved as
    having no person or as unreadable keeps that result until the file changes or you use **Clear saved results** and
    analyse again.
  - **Library**: a damaged or locked database is a message instead of a window that does not open, a drive that drops
    during an analysis no longer loses saved poses, and the summary names folders and files that were skipped.
  - **Cards**: two cards of the same name can both be chosen, a card that was removed can be replaced with **Apply**,
    and trying RTMW3D-x no longer forgets the card.
  - **Window**: controls and result groups go on a second line instead of overlapping in a narrow window, and dragging
    a reference out of the compare view no longer changes the person.
  - **Setup**: a download goes on after a broken connection, an install that was cut off repairs itself, and PyTorch
    stays below 2.16, which the NLF engine cannot use.
- **0.3.0**
  - Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
    `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus.
  - Started the usual way, nothing changes.
- **0.2.0**: A preview of the new RulZ look.
  - **Try the new UI** in the top bar switches at once and keeps the input, the library, the results and a running
    analysis.
  - The new look has a rail on the left (Help, the theme, Settings, and a ring while a library is analysed), a header
    with the counts, the engine and **Unload**, a controls bar over the results with **-** and **+** buttons for the
    numbers, and a compare view with **Copy image**, **Open folder** and **Save copy** buttons.
  - Settings and Help open as panels on the right, with **Light mode**, a page size from 75% to 110% (90% by default)
    and **Back to the old UI**.
  - The old look is unchanged and stays the default for now.
- **0.1.4**
  - Scanning a library's folders is faster, most of all on network drives: the app no longer asks the drive where
    every subfolder really lives, only for the library folder itself and for junctions.
  - On a local disk a 3,600-folder library lists about three times faster; the list of images found is unchanged.
- **0.1.3**: The window no longer stalls.
  - **Settings** opens at once and fills in the graphics cards when they are found, and **Clear saved results** runs
    in the background (a large library took many seconds).
  - Closing hides the window straight away while it finishes saving.
  - Re-scoring keeps the selected tile, creating a library loads it once instead of up to three times, and Compare
    opens faster.
  - A pasted image is deleted as soon as another input replaces it, and a flipped copy dragged back onto the input
    keeps working.
  - Closed dialogs no longer use memory, and unexpected errors are written to `logs/errors.log` in the data folder.
- **0.1.2**: Fixes and speed-ups from an audit.
  - The **Unreadable** and **Engine error** lists no longer freeze the window (4,000 entries took 32 seconds on every
    slider move; now a few milliseconds).
  - A broken `settings.json` is kept as `settings.json.corrupt-<time>` next to it instead of being replaced by the
    defaults, a file saved with a BOM loads normally, and settings problems and failed saves are shown in the window.
  - Loading a large library is about twice as fast (5,000 images: 2.8 s to 1.4 s).
  - Model setup checks each file once instead of up to three times.
  - Removing a library or pruning no longer fails when a thumbnail is open in another program.
- **0.1.1** (launcher 1.34.1)
  - A new app icon in the suite's style (two standing figures in the same pose, one red, on the black tile with the
    red rim).
  - The window and taskbar show it too, instead of the plain R mark.
- **0.1.0** (launcher 1.33.0): First release in the suite, installed from source.
  - The graphics card setting starts on **Automatic**: an RTX 4060 Ti if there is one, otherwise the first NVIDIA
    card.

</details>

## Getting started

You need **Python 3.12, 3.13 or 3.14** (3.15 does not work yet) and, for the default engine, an **NVIDIA card**. See
[Prerequisites](Prerequisites).

1. Install it from the launcher, under **Images**. This downloads about 3 GB.
2. Once, before the first analysis: double-click **Setup models.bat** in the app folder (about 1.01 GB). It shows the
   license notes and asks before downloading.
3. Click **Launch**. The window opens without a console.

<details>
<summary>What setup does, and installing without the launcher</summary>

- Setup makes the app's own Python environment and downloads CUDA PyTorch and the other libraries.
- **Setup models.bat** lists the three model files. Every file is checked for its exact size and SHA-256.
- Outside the launcher, run `install.bat`, then `Setup models.bat`, then `start-windows.bat` in the app folder.

</details>

## Using it

1. **Make a library:** in the Library panel click **New**, name it and add reference folders or single files.
2. **Analyse** it. The first run takes a while.
3. **Give an input image:** **Browse**, **Paste** or drop an image. If several people are found, click the one to
   match, or press Tab until the picture is outlined and use the Left and Right keys.
4. **Review the results:** the best matches come first.
5. **Use a match:** double-click it for the compare view, or drag it onto ComfyUI.

To search for something else than the input shows, click **Search options** by the sliders. To match many images at once,
click **Batch**.

<details>
<summary>More about analysing, sorting and copying</summary>

- **Stop** and **Analyse** again later resumes, and unchanged files are skipped.
- A folder that cannot be read is skipped, and the images that were found are added. A file that was locked for a
  moment is listed under **Engine error** and tried again at the next **Analyse**.
- The **Pose** and **Facing** sliders change how much each part counts.
- **Match mirrored poses** also finds mirror-image poses.
- A minimum score and top-N limit trim the list.
- Right-click a match to copy the image or its path, open its folder or save a copy.
- **Pose skeleton** in the same menu copies or saves the matched person as an OpenPose picture for ControlNet
  (`<name>-pose.png`). It has no hands and no face, and a hidden limb is the model's guess.
- The panel says how many images are new or changed, when you choose a library and when you come back to the window.

</details>

<details>
<summary>What the search options do</summary>

- **Facing wanted**: keep the pose but look for references that face another way: front, three-quarter, profile, back
  three-quarter or back. Left and right are the image's. **Same as input** is the default.
- **Compare**: turn **Arms**, **Legs** or **Head** off to leave them out of the score. A part stays on when too little of
  the input would be left to compare, and the app says so.
- **Check everyone in a photo**: rank each picture by the best matching person in it, not only the main one. People much
  smaller than the main person are skipped. ComfyUI still gets the whole picture.
- **Show only**: hide results by the way they face, when their legs or arms are not in frame, or when fewer limbs were
  compared than you ask for. The counts show how many results face each way. *In frame* means inside the picture; with
  the NLF engine a limb hidden behind something still counts.
- Your choices are remembered. While the options are closed, a line under the sliders shows what is on, and **Reset
  options** puts everything back. In a small window the opened options take the place of the sliders.

</details>

<details>
<summary>Group similar poses</summary>

- Switch it on in **Search options**. Poses that are nearly the same and face the same way share one tile.
- **Similar** goes from 50 to 100 and starts at 85. Higher asks for poses that are more alike.
- Only the first 500 results are grouped; the line over the results says so.
- Copy, save, drag, pin and hide act only on the tiles you selected. Hide a group's tile and the next best takes its
  place.
- Right-click a tile with a badge for **Show similar** and **Select all similar**.
- A turned head, or a wrist that cannot be seen, may still be grouped with a different one.

</details>

<details>
<summary>Pin, hide and save several</summary>

- Right-click a result to **Pin** or **Hide** it, or press P or H. **Hidden** pictures leave the matches; the **Hidden**
  chip shows them, and **Show again** brings one back.
- Ctrl+click, Shift+click and Ctrl+A select several. A right-click on one of them is then for all: **Save N copies**, pin or
  hide.
- **Clear used mark** and **Clear all used marks** take away the check on pictures you have copied, saved or dragged out.
- **Stop saving** ends a long save after the file it is writing.
- A picture that was moved or renamed has no marks.

</details>

<details>
<summary>Match many images at once (Batch)</summary>

- Click **Batch**, or drop several images on the app. Set **Matches per image** and press **Start**.
- The batch uses the main window's library, sliders and options as they are at that moment.
- When an image shows several people, **Person 1 of 2** under it chooses who is matched.
- Every match starts picked. Click one to leave it out, or double-click it to compare.
- **Save picks** names each copy after its input, the match's number and the reference. Nothing is overwritten.
- **Stop** keeps the finished rows. Closing the Batch window does not stop the batch.
- Closing the app during a batch asks first: it stops the batch, and matches you have not saved are lost.
- Once a batch has ended, closing the app, **Start again** and **Clear** ask first while there are picked matches you have not saved.
- Analysing, clearing saved results and changing libraries are off until the batch ends.

</details>

## The new look (preview)

Click **Try the new UI** in the top bar to see the new RulZ look; **Settings** > **Back to the old UI** returns. The
choice is remembered. Everything works the same in both: only the layout and the sizes change.

<details>
<summary>What is where in the new look</summary>

| Part | What it holds |
| --- | --- |
| **Rail** (left) | **Help**, the theme and **Settings** at the foot; a ring shows the progress of an analysis |
| **Header** | What the results show, the engine, and **Unload** |
| **Controls bar** over the results | The **Pose** and **Facing** sliders, **Match mirrored poses**, and **Minimum score** and **Show top** with **-** and **+** buttons |
| **Library** | **Remove library** is in the library's **...** menu |
| **Settings** panel | The engine, card and idle time wait for **Apply**; **Light mode**, the **page size** (75% to 110%, in 5% steps) and **Back to the old UI** apply at once |
| **Compare** | A header with the score, **Show flipped**, **Copy image**, **Open folder** and **Save copy** |

</details>

## Engines and graphics cards

| Engine | Needs |
| --- | --- |
| **NLF (GPU)**, the default | An NVIDIA card |
| **RTMW3D-x (CPU only)** | No graphics card |

<details>
<summary>Choosing the card, and when the model is loaded</summary>

- **Settings** picks the card. Until you choose one, the app uses an RTX 4060 Ti if the PC has it and otherwise the
  first NVIDIA card (the engine badge then says **Automatic card**).
- The model is loaded on the first search or analysis.
- It is unloaded after the idle time set in Settings (5 minutes by default), or at once with the power button in the
  top bar (**Unload** in the new look).

</details>

## Model licenses

The NLF model file is released for **noncommercial research use only**, and the person detector's terms are not
confirmed. **Setup models.bat** shows these notes before it downloads anything; you are responsible for following the
model licenses. The app's own code is MIT licensed.

## Where things are kept

Reference images are only read: the app never changes, moves or deletes them.

| What | Where |
| --- | --- |
| Settings, marks, the library database and thumbnails | `%LOCALAPPDATA%\RulZ Pose and Body Match\` |
| Error log | `logs\errors.log` in that folder |
| Model files | `models\` in the app folder |

## If something goes wrong

- **The app does not start:** it shows a message and writes the error to the error log above. If the install is not
  complete, run `install.bat` in the app folder again.
- **A model file is missing:** run **Setup models.bat**, then choose the image again or press **Analyse**.

More is in the
[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Pose-and-Body-Match/README.md#readme).
