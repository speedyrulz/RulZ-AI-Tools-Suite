# RulZ Pose and Body Match

Compares one input image with a library of reference images and ranks the references by how closely the person's
body pose and facing direction match the person in the input. The best matches come first; a compare view shows the
two people side by side with their skeletons, and a match can be dragged straight onto ComfyUI's page.

![Main window](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/pose-match/screenshots/01-main-window.png)

*Taken with the built-in test engine and drawn stick figures, not real photos.*

## Recent versions

- **0.4.0**: **Search options**, a new button by the sliders. **Facing wanted** looks for your input's pose from another
  side, for example in profile or from behind. **Compare** leaves the arms, the legs or the head out of the score.
  **Show only** keeps the results that face a chosen way, have the arms or legs in frame, or had enough limbs to
  compare. The compare view follows the same choices. Everything is off at the start, and the results are then the
  same as before.
- **0.3.7**: NLF-L needs less graphics memory, with the same results. The parts of the model that the app never uses
  are let go of after loading (about 160 MiB), and spare memory is given back after each image: while the model
  waits, PyTorch keeps about 450 MiB instead of up to 1,100 MiB (measured on an RTX 5060 Ti; the driver's own share
  comes on top).
- **0.3.6**: less memory, with the same results. **Photos**: opening, previewing or analysing a 24 MP photo needs 25%
  less memory at its peak, 45% less when the photo is stored sideways, and 70% less for a transparent PNG. **Large
  libraries**: loading 100,000 saved results needs half the memory, and ranking them needs far less. **Compare**: the
  flipped copy of a mirrored match is made after its picture is shown, not at the same time. **Command line**: `rank`
  ends the engine, which frees the graphics card, before it ranks.
- **0.3.5**: less waiting, with the same results. **Network drives**: a library whose images are on a slow drive opens
  and is scanned many times faster, because its files are looked at 16 at a time. **Removing a library**,
  **switching the engine or card** and **Unload now** no longer freeze the window: they go on in the background. **NLF-L** starts a
  little faster: the graphics card is looked up once instead of twice.
- **0.3.4**: analysing a library with NLF-L is about 25% faster, with the same saved poses: the next image is read
  while the graphics card works on the current one (190 instead of 255 ms per 12 MP photo on an RTX 3060). RTMW3D-x
  already uses the whole processor and is unchanged.
- **0.3.3**: faster, with the same scores. **Adding files**: picking thousands of files for a library no longer
  freezes the window (0.04 instead of 11 seconds for 5,000 files on the test machine). **Pasting**: a pasted 12 MP
  photo is ready 3 to 5 times faster. **Large libraries**: matching a new image or another person against 20,000
  images takes about 30% less time, and its saved results are read about 25% faster.
- **0.3.2**: less work and less memory, with the same scores. **Sliders**: moving a weight slider in a large library is
  several times faster (30 instead of 160 ms for 20,000 images on the test machine). **Memory**: images that fail in
  the engine no longer stay in memory during a long analysis, and the window lets go of old results, previews and
  folder pickers. **Settings**: changing only the idle minutes keeps the loaded model, a running analysis and the
  results. **Library**: opening a large library is faster, and analysing one with no new files no longer rewrites
  its database entries. A closed compare window is no longer scored in the background.
- **0.3.1**: fixes from an audit. **Images**: 16-bit grey images no longer turn white, a transparent colour becomes
  white in every kind of PNG, a photo with a damaged EXIF entry and HEIC photos named `.jpg` can be read. An image that
  was already saved as having no person or as unreadable keeps that result until the file changes or you use **Clear
  saved results** and analyse again. **Library**: a damaged or locked database is a message instead of a window that
  does not open, a drive that drops during an analysis no longer loses saved poses, and the summary names folders and
  files that were skipped. **Cards**: two cards of the same name can both be chosen, a card that was removed can be
  replaced with **Apply**, and trying RTMW3D-x no longer forgets the card. **Window**: controls and result groups go on
  a second line instead of overlapping in a narrow window, and dragging a reference out of the compare view no longer
  changes the person. **Setup**: a download goes on after a broken connection, an install that was cut off repairs
  itself, and PyTorch stays below 2.16, which the NLF engine cannot use.
- **0.3.0**: Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the
  usual way, nothing changes.
- **0.2.0**: a preview of the new RulZ look. **Try the new UI** in the top bar switches at once and keeps the input,
  the library, the results and a running analysis. The new look has a rail on the left (Help, the theme, Settings,
  and a ring while a library is analysed), a header with the counts, the engine and **Unload**, a controls bar over
  the results with **-** and **+** buttons for the numbers, and a compare view with **Copy image**, **Open folder**
  and **Save copy** buttons. Settings and Help open as panels on the right, with **Light mode**, a page size from
  75% to 110% (90% by default) and **Back to the old UI**. The old look is unchanged and stays the default for now.
- **0.1.4**: scanning a library's folders is faster, most of all on network drives: the app no longer asks the
  drive where every subfolder really lives, only for the library folder itself and for junctions. On a local
  disk a 3,600-folder library lists about three times faster; the list of images found is unchanged.
- **0.1.3**: the window no longer stalls. **Settings** opens at once and fills in the graphics cards when they
  are found, and **Clear saved results** runs in the background (a large library took many seconds). Closing
  hides the window straight away while it finishes saving. Re-scoring keeps the selected tile, creating a library
  loads it once instead of up to three times, and Compare opens faster. A pasted image is deleted as soon as
  another input replaces it, and a flipped copy dragged back onto the input keeps working. Closed dialogs no
  longer use memory, and unexpected errors are written to `logs/errors.log` in the data folder.
- **0.1.2**: fixes and speed-ups from an audit. The **Unreadable** and **Engine error** lists no longer freeze the
  window (4,000 entries took 32 seconds on every slider move; now a few milliseconds). A broken `settings.json`
  is kept as `settings.json.corrupt-<time>` next to it instead of being replaced by the defaults, a file saved
  with a BOM loads normally, and settings problems and failed saves are shown in the window. Loading a large
  library is about twice as fast (5,000 images: 2.8 s to 1.4 s). Model setup checks each file once instead of up
  to three times. Removing a library or pruning no longer fails when a thumbnail is open in another program.
- **0.1.1** (launcher 1.34.1): a new app icon in the suite's style (two standing figures in the same pose, one red,
  on the black tile with the red rim). The window and taskbar show it too, instead of the plain R mark.
- **0.1.0** (launcher 1.33.0): first release in the suite, installed from source. The graphics card setting starts
  on **Automatic**: an RTX 4060 Ti if there is one, otherwise the first NVIDIA card.

## Getting started

1. Install it from the launcher, under **Images**. Setup makes the app's own Python environment and downloads CUDA
   PyTorch and the other libraries (about 3 GB). It needs Python 3.12 or newer.
2. Once, before the first analysis: double-click **Setup models.bat** in the app folder. It lists the three model
   files (about 1.01 GB in all), shows their license notes and asks before downloading. Every file is checked for
   its exact size and SHA-256.
3. Click **Launch**. The window opens without a console.

Outside the launcher, run `install.bat`, then `Setup models.bat`, then `start-windows.bat` in the app folder.

## Using it

1. **Make a library:** in the Library panel click **New**, name it and add reference folders or single files.
2. **Analyse** it. The first run takes a while; **Stop** and **Analyse** again later resumes, and unchanged files are
   skipped.
3. **Give an input image:** **Browse**, **Paste** or drop an image. If several people are found, click the one to
   match.
4. **Review the results:** the **Pose** and **Facing** sliders change how much each part counts, **Match mirrored
   poses** also finds mirror-image poses, and a minimum score and top-N limit trim the list.
5. **Narrow the search:** click **Search options** (see below).
6. **Use a match:** double-click it for the compare view, drag it onto ComfyUI, or right-click it to copy the image
   or its path, open its folder or save a copy.

## Search options

Click **Search options** by the sliders. Your choices are remembered, a line under the sliders shows what is on while
the options are folded away, and **Reset options** puts everything back. In a small window the options take the place
of the sliders until you fold them again.

- **Facing wanted**: keep the pose but look for references that face another way: front, three-quarter, profile, back
  three-quarter or back. Left and right are the image's. **Same as input** is the default.
- **Compare**: turn **Arms**, **Legs** or **Head** off to leave them out of the score. A part stays on when too little of
  the input would be left to compare, and the app says so.
- **Show only**: hide results by the way they face, or when their legs or arms are not in frame, or when fewer limbs
  were compared than you ask for. The counts show how many results face each way. *In frame* means inside the picture;
  with the NLF engine a limb hidden behind something still counts.

## The new look (preview)

Click **Try the new UI** in the top bar to see the new RulZ look; **Settings** > **Back to the old UI** returns. The
choice is remembered. Everything works the same in both: only the layout and the sizes change.

- **Rail** (left): **Help**, the theme and **Settings** at the foot; a ring shows the progress of an analysis.
- **Header**: what the results show, the engine, and **Unload**.
- **Controls bar** over the results: the **Pose** and **Facing** sliders, **Match mirrored poses**, and
  **Minimum score** and **Show top** with **-** and **+** buttons. **Remove library** is in the library's **...** menu.
- **Settings** panel: the engine, card and idle time wait for **Apply**; **Light mode**, the **page size** (75% to
  110%, in 5% steps) and **Back to the old UI** apply at once.
- **Compare**: a header with the score, **Show flipped**, **Copy image**, **Open folder** and **Save copy**.

## Engines and graphics cards

- **NLF (GPU)** is the default and needs an NVIDIA card. Settings picks the card; **Automatic** prefers an RTX 4060 Ti
  and otherwise takes the first NVIDIA card. The model is loaded on the first search or analysis and unloaded after
  the idle time set in Settings (5 minutes by default), or at once with the power button in the top bar.
- **RTMW3D-x (CPU only)** needs no graphics card.

## Model licenses

The NLF model file is released for **noncommercial research use only**, and the person detector's terms are not
confirmed. **Setup models.bat** shows these notes before it downloads anything; you are responsible for following the
model licenses. The app's own code is MIT licensed.

## Where things are kept

- Settings, the library database and thumbnails: `%LOCALAPPDATA%\RulZ Pose and Body Match\`.
- Model files: `models\` in the app folder.
- Reference images are only read: the app never changes, moves or deletes them.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Pose-and-Body-Match/README.md#readme)
