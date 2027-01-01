![RulZ](simplecut/assets/logo_light.png)

# RulZ Simple Video Clip Extractor

A small Windows video trimmer with frame-accurate stepping and In/Out marks.
Clips are exported either **lossless** (stream copy, when In and Out are on
keyframes) or **re-encoded with NVIDIA NVENC** to MP4.

- **[Clip list](#clip-list)**: collect several clips of a video and export them
  in one go.
- **[Scene cuts](#scene-cuts)**: find where the shots change, then mark or list
  each scene with one key.
- **[Sound waveform](#sound-waveform)**: see speech, claps and silence around
  the playhead while you place In and Out.
- **[Distortion repair](#distortion-repair)**: the lens, perspective and horizon
  corrections of RulZ Image Distortion Repair, on every clip and frame you
  export.
- **[Joined recordings](#joined-recordings)**: the app finds files made of
  several recordings and offers a fixed copy.

## Contents

- **Start**: [Download](#download) · [Requirements](#requirements) ·
  [Run](#run) · [Controls](#controls)
- **Watch**: [Loop](#loop) ·
  [Next and previous video](#next-and-previous-video)
- **Save pictures**: [Saving a frame](#saving-a-frame) ·
  [Saving every frame of a clip](#saving-every-frame-of-a-clip)
- **Change the picture**: [Rotation and flip](#rotation-and-flip) ·
  [Crop](#crop) ·
  [Match colour to a reference photo](#match-colour-to-a-reference-photo) ·
  [Distortion repair](#distortion-repair)
- **Choose and export clips**: [Fixed-length clips](#fixed-length-clips) ·
  [Clip list](#clip-list) · [Scene cuts](#scene-cuts) ·
  [Sound waveform](#sound-waveform) · [Marks and export](#marks-and-export) ·
  [Quick export](#quick-export) ·
  [Export as a training dataset](#export-as-a-training-dataset) ·
  [Save the sound as WAV](#save-the-sound-as-wav)
- **Files and settings**: [Open last export](#open-last-export) ·
  [Close video](#close-video) · [Joined recordings](#joined-recordings) ·
  [Settings](#settings)
- **Project**: [Layout](#layout) · [License](#license)

The [wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor) has a quick start and a
[troubleshooting page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor-Troubleshooting).

| Dark | Light |
| --- | --- |
| ![RulZ Simple Video Clip Extractor in the dark theme, with a 16:9 crop box and a 2.5 second fixed-length selection: the frame at the playhead on the left, the clip's last frame on the right](docs/screenshots/main-dark.png) | ![The same view in the light theme](docs/screenshots/main-light.png) |

| Choose your look (first launch) | Match colour to a reference photo |
| --- | --- |
| ![First-launch prompt with Dark and Light cards](docs/screenshots/choose-your-look.png) | ![Skin-tone colour match dialog with a drawn sample face](docs/screenshots/colour-match.png) |

## Download

**Option 1, the easiest: the launcher.** Open the
[RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite)
launcher, click **RulZ Simple Video Clip Extractor** (under **Video**) and
click **Install**. It installs ffmpeg first if it is not on your PATH yet.

**Option 2: the zip.**

1. Open the
   [clip extractor releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases?q=clip-extractor-v)
   and take the newest one, named `clip-extractor-v...`. (The release marked
   *Latest* is the launcher, not this app.)
2. Download `RulZ-Simple-Video-Clip-Extractor-v*-win64.zip` and unzip it
   anywhere.
3. Run `RulZ Clip Extractor.exe`.

No Python is needed for the zip, but ffmpeg and ffprobe must be on your PATH
(see below).

To build that zip yourself:

```
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python packaging\build.py
```

## Requirements

- Windows 10/11
- Python 3.10+ on PATH, only to run from source (the release zip needs none)
- `ffmpeg` and `ffprobe` on PATH (`winget install Gyan.FFmpeg`)
- An NVIDIA GPU with current drivers for NVENC export

## Run

Double-click `run.bat`. It creates a `.venv` on first run, installs the
dependencies from `requirements.txt` (PySide6 6.7.1 or newer, PyAV 15.1 or
newer, numpy, OpenCV), and starts the app. When `requirements.txt` changes (an
update added a package), the next start installs it.

You can also pass a video, with a full or a relative path:
`run.bat "C:\path\to\video.mp4"`.

Manual alternative:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Controls

The key is also shown on the button in [brackets], in its tooltip, or beside
the menu item.

Tab moves from the video through the buttons, the boxes and the clip list. Space
or Enter then presses the button you are on, the arrow keys change the volume or a
choice, and Esc goes back to the video.

**Playback**

| Action | Button | Key |
| --- | --- | --- |
| Go to start | ⏮ | Home |
| Previous keyframe | ◀K | Shift+Left |
| Previous frame | ◀ | Left |
| Play / pause | ▶ | Space |
| [Loop](#loop) on / off | Loop | P |
| Next frame | ▶ | Right |
| Next keyframe | K▶ | Shift+Right |
| Go to end | ⏭ | End |
| Mute | 🔊 | M |

**Marks and export**

| Action | Button or menu | Key |
| --- | --- | --- |
| Mark In | Mark In | I |
| Mark Out | Mark Out | O |
| Export | Export… (it reads "Export (lossless)…" or "Export (NVENC)…" once a clip is marked) | Ctrl+E |
| Quick export | Quick export | Ctrl+Shift+E |
| Add selection to the clip list | Add to list | A |
| Export the clip list | Export list | Ctrl+Shift+A |
| Save frame as PNG | Save frame PNG | S |
| Every frame of the selection as PNG | Frames as PNG… | Ctrl+P |
| Open last export | Open last export | Ctrl+Shift+O |
| [Listed clips as a training dataset](#export-as-a-training-dataset) | File → Export list as dataset…, or right-click clips → Export as dataset… | none |
| [Sound of the selection as WAV](#save-the-sound-as-wav) | File → Save sound as WAV, or right-click clips → Save sound as WAV | none |

**Scene cuts**

| Action | Button or menu | Key |
| --- | --- | --- |
| Find scene cuts | Scene cuts | X |
| Previous scene cut | ◀S | Page Up |
| Next scene cut | S▶ | Page Down |
| Mark the scene at the playhead | Scenes → Select this scene | Shift+X |
| Add every scene to the clip list | Scenes → Add scenes to clip list | Ctrl+Shift+X |
| Fill with clips | Scenes → Fill with clips… | Ctrl+Shift+F |

**Picture and view**

| Action | Button or menu | Key |
| --- | --- | --- |
| Rotate 90° clockwise | Rotate 90° ⟳ | R |
| Flip horizontally | Flip ↔ | F |
| Toggle crop box | Crop | C |
| Move / resize the crop box | (focus on the video) | Alt+arrows / Alt+Shift+arrows |
| Match colour to reference photo | Match colour… | B |
| Distortion repair ([keys in its window](#distortion-repair)) | Distortion repair… | D |
| Show or hide the sound waveform | View → Show sound waveform | W |

**Fixed length**

| Action | Button | Key |
| --- | --- | --- |
| Toggle fixed length | Fixed length | L |
| Move clip box | Move clip row: ⏮ ◀K ◀ ▶ K▶ ⏭ | Ctrl + the playback keys |
| Move clip box to the previous or next scene cut | ◀S / S▶ | Page Up / Page Down |
| Next clip | Next clip | N |

**Files and settings**

| Action | Menu | Key |
| --- | --- | --- |
| Open a video (or drop it on the window) | File → Open… | Ctrl+O |
| [Next video](#next-and-previous-video) | File → Next video | Ctrl+Page Down |
| [Previous video](#next-and-previous-video) | File → Previous video | Ctrl+Page Up |
| Close video | File → Close video | Ctrl+W |
| Preferences | Settings → Preferences… | Ctrl+, |
| Quit | File → Quit | Ctrl+Q |

### Playback and timeline

- **Seek**: click or drag on the timeline.
- **Keyframes**: light ticks on the timeline. A red "● keyframe" tag shows next
  to the time when the current frame is a keyframe.
- **In/Out range**: shaded dark red, with a white IN and a red OUT marker.
- **Sound**: the speaker button mutes (M) and the slider next to it sets the
  volume; both are remembered between runs. Frame stepping and scrubbing are
  silent.

A video shows as soon as it opens. Its keyframes are found in the background,
and the status bar says "finding keyframes…" until then. Keyframe stepping and
lossless export become available when the scan is done.

<details>
<summary>Scan time, slow seeks, sync and preview colours</summary>

- The keyframe scan takes about a second per 400 MB. The result is kept per
  video in `%LOCALAPPDATA%\SimpleCut\keyframes`, beside the clip lists, so
  there is no wait when you open the video again, unless the file or ffmpeg has
  changed. Recordings joined into one file, H.264 or HEVC in AVI, and files that
  don't say where their picture ends (a recording that was cut off, for example)
  are scanned every time.
- On video where an exact seek is slow (typically 4K), dragging along the
  timeline or dragging the fixed-length box shows the nearest earlier keyframe
  while the mouse moves and the exact frame as soon as you let go.
- During playback the audio is the master clock and the video frames follow
  it, so they stay in sync. Files without an audio track play against a wall
  clock.
- The preview converts colours the way players do: with the video's own colour
  matrix, and BT.709 for untagged video from 720 lines up.

</details>

A DASH manifest (a small text file that lists where the video is) renamed to a
video file is refused. Open the video itself.

## Loop

The **Loop** button beside the speaker button (P) plays a range over and over, and is remembered between runs. With
Fixed length on it loops the clip box; otherwise from In to Out (In alone runs to the end, Out alone from the start);
with nothing marked, the whole video.

The last frame shown is the last frame of the clip, as Out is exclusive. Play starts at the start of the range if the
playhead is outside it or on its last frame. Moving the box or the marks while it plays counts at once. A range of one
frame does not loop.

## Next and previous video

**File → Next video** (Ctrl+Page Down) and **File → Previous video**
(Ctrl+Page Up) step through videos without the Open dialog.

- The list is the videos in the folder of the open one (not subfolders), in
  the order Explorer shows them (`clip2` before `clip10`). It is read again at
  every step.
- Drop two or more files, or a folder, on the window to step through just
  those. Files that are not videos are left out; nothing else is, also not the
  app's own exports.
- The list of an opened file's folder leaves out the app's unfinished files
  and its own exports (such as `holiday_clip_full.mp4` next to `holiday.mp4`).
  If you open an export yourself, exports are in the list too.
- A fixed copy of joined recordings takes the place of its original.
- The title shows the place in the list, such as `(12 of 40)`. The list does
  not wrap around; at either end the status bar says so.
- A file that can't be opened is passed over, and the status bar says which.
- A video reached this way does not bring up the question about joined
  recordings. The status bar says that it looks like joined recordings and
  where the menu command is (File → Make a fixed copy…).
- **Keep crop and length for the next video** works here too, and a running
  export goes on.

## Saving a frame

Press **S** (or the "Save frame PNG" button) to save the current frame as a PNG
at full source resolution, at once and with no dialog.

- **Where**: the output folder.
- **Name**: `<video name>_<timecode>_f<frame>.png`, with `_repair` added while a
  distortion repair is on, and `_crop` while the crop is on.
- **Name already taken**: the new file gets `_1`, `_2`, ...; nothing is
  overwritten.
- **While it saves**: the PNG is compressed in the background, so the app stays
  responsive on 4K frames. The status bar shows the saved path when it is
  written.

<details>
<summary>Non-square pixels (HDV, DVD)</summary>

Non-square-pixel video (HDV 1440×1080, DVD) is shown, cropped and saved in its
stored pixels, so it looks horizontally squeezed. Re-encoded exports keep the
source's pixel aspect flag, except distortion-repair exports, which come out
with square pixels (squeezed the same way).

</details>

## Saving every frame of a clip

Select a clip (In/Out marks, a lone mark, or the fixed-length box) and press
**Ctrl+P** to write every frame of it as a PNG. The "Frames as PNG…" button and
File → "Save every frame as PNG…" do the same. In the clip list, right-click
clips and choose "Export frames as PNG" to do it for each of them.

**This can take many gigabytes** for long clips or 4K video. The app asks before
it starts and warns when the drive does not have the room.

| | |
| --- | --- |
| **What** | One PNG per source frame from In (included) to Out (not included), nothing dropped and nothing repeated |
| **Frame rate** | Not changed, so neither Quick export's 24 fps default nor a [video model](#frames-for-a-video-model) applies here |
| **Where** | A new folder per clip in the output folder: `<video name>_<In timecode>_f<In frame>_frames` |
| **File names** | `<video name>_f000030.png`, numbered by each frame's place in the video, so a clip from frame 30 starts at `f000030` |
| **Picture settings** | The same as a clip export: rotation, flip, crop, "Scale to" size, colour match and distortion repair |
| **Before it starts** | The app shows the number of frames, a rough disk size and the folder name. Cancel there and nothing happens |
| **While it runs** | The status bar shows a progress bar and **Cancel**, as for Quick export |

One export runs at a time, so Quick export and Export list wait (and the other
way round).

<details>
<summary>Folder names, variable frame rate, cancelling and speed</summary>

- **Folder names**: `_repair` and `_crop` are added when those are on. An
  existing folder gets `_1`, `_2`, ... instead of being reused.
- **Variable-frame-rate video**: each frame it really has is written, in order.
  The files are numbered one after another from the first number, so later names
  can differ from the S key's (which counts by time), and the frame count asked
  about is an estimate.
- **Whose settings**: from the button or Ctrl+P the picture settings are the
  ones set now; from the clip list, each clip's own. The colours are the ones
  the S key's PNG has.
- **Cancelling, a failure, or closing the app** removes the PNG files that clip
  had written (only those, and the folder if it is then empty). Folders of clips
  that were already finished are kept.
- **Several clips**: when one fails, the rest still run and a message at the end
  shows the first failure.
- **Speed**: the video is decoded on the CPU, not the graphics card. A clip with
  distortion repair is slower, because every frame goes through the repair in
  Python before it is written.

</details>

## Rotation and flip

- **R** (or the Rotate button) turns the picture 90° clockwise. The fourth press
  returns to upright.
- **F** (or the Flip button) mirrors the picture left-to-right.

Both act on what you see on screen, in any order: rotate always turns the
current view clockwise and flip always mirrors the current view. Both reset when
a new file is opened.

The label next to the buttons shows the added rotation, whether the view is
mirrored, and the file's own rotation flag if it has one. Sources that carry
their own rotation flag (phone recordings) are shown upright automatically.

Exports keep the rotation and flip:

| Export | Rotation | Flip |
| --- | --- | --- |
| **Frame PNG** | In the pixels | In the pixels |
| **NVENC re-encode** | In the pixels | In the pixels |
| **Lossless** | As a rotation flag in the file | Not possible: lossless is unavailable while the view is mirrored; use NVENC |

A rotated lossless cut of a `.ts`, `.m2ts`, `.mts`, AVI or FLV file, or of another
type without a rotation flag such as `.mpg`, is saved as MKV. An AVI with B-frames can't be
rotated losslessly; use NVENC.

<details>
<summary>How a lossless cut keeps the rotation</summary>

- Pixels cannot change without re-encoding, so rotation alone is written as a
  display-rotation flag in the container (MP4, MOV, MKV, WebM), which every
  mainstream player honours.
- MPEG-TS (.ts, .m2ts, .mts), AVI and FLV have no such flag, which is why these
  become MKV. The Export dialog says so, and refuses a .ts/.avi/.flv name for
  it.
- An AVI with B-frames (many DivX/Xvid and H.264 AVIs) stores no timestamps that
  MKV can take.
- A flip has no reliably honoured flag.

</details>

## Open last export

**Open last export** (button beside Quick export, or File → Open last export,
Ctrl+Shift+O) closes the current video and opens the clip most recently written
by Export, Quick export or Export list (not frame PNGs, dataset clips or WAV
files). It is remembered between runs.

If that file has been moved or deleted, the button greys out (checked at start,
after each export and when you use it).

## Close video

**File → Close video** (Ctrl+W) unloads the current file and returns the app
to its empty state: marks, crop, fixed-length selection, rotation, flip, colour
match and distortion repair are all cleared. With **Settings → Keep crop and
length for the next video** on, the next video still gets the crop and Fixed
length (see [Crop](#crop)).

## Crop

Press **C** (or the Crop button) to show a crop box over the video. Drag
inside the box to move it, drag an edge or corner to resize it, or drag
outside it to draw a new box. The size and position (in source pixels, after
rotation) are shown above the box and in the crop panel. With the keyboard, with
the focus on the video, **Alt+arrows** move the box and **Alt+Shift+arrows**
resize it (right and down make it larger); hold a key down to go faster.

- **Aspect** locks the box shape: Free, 16:9, 9:16, 4:3, 3:4, 1:1, 21:9,
  2.39:1, 3:2, 2:3, or Custom (type `W:H`, e.g. `5:4`, or a decimal).
- **Output**: "Crop size" exports the box at its native pixel size. "Scale to"
  lets you type an output width and height.
- **Rotating** the video rotates the box with it (and flips the aspect, so 16:9
  becomes 9:16).
- **Crop and scale need re-encoding**, so the Export dialog only offers NVENC
  while the crop is on. Frame PNGs are cropped (and scaled) too.
- **Known limit**: in a recording that changes picture size half-way, the crop
  in an exported clip can sit elsewhere after the change. The frame PNG saved
  with S follows the preview.

<details>
<summary>How the box resizes, and the order of the steps</summary>

- Picking another aspect grows the box to the largest one of that shape that
  fits the frame, as close as the frame allows to where the box was (a 9:16 box
  at the left edge becomes the 1:1 box at the left edge). Free keeps the box as
  it is.
- With "Scale to", the box is locked to the shape of the output size. With an
  aspect preset chosen, editing one dimension fills in the other.
- The filter order on export is rotate, flip, crop, colour match, scale, then
  frame-rate change. A lower frame rate runs right after the crop instead, so
  the later steps see fewer frames.
- **Settings → Keep crop and length for the next video** (off by default, remembered) carries the crop box with its
  Aspect choice, the "Scale to" size and Fixed length to the next video you open, also after Close video. It does not
  carry rotation, flip, colour match or distortion repair.

  Another frame size gets a box of the same shape, about as large for that frame and at the same place in it. The crop
  is not carried if the picture was rotated, flipped or repaired; the status bar says so. No crop or Fixed length setup
  is kept when you quit the app.

</details>

## Match colour to a reference photo

1. Stop on a frame that shows the person and press **B** (or "Match colour…" on
   the crop row).
2. Choose a reference photo of the same person (JPEG, PNG, HEIC and most other
   formats).
3. Drag a box over the person's skin in each image; face or cheek works best. No
   box means the whole image. With the keyboard, Tab to an image: the arrow keys
   make and move the box, Shift+arrows resize it and Delete removes it.
4. Check the Result panel, which shows the corrected frame live. The line below
   it shows the skin averages before, in the reference, and after.
5. Press **Apply**. The preview, frame PNGs and every export now use the
   correction.

- **Strength** blends between the original and the full correction. At 0 % there
  is nothing to apply, and Apply leaves the video uncorrected.
- **Match contrast** (ticked by default): untick it to leave the contrast
  (gamma) term out and keep only the exposure and colour balance.
- **Clear** removes the correction, and opening another video starts clean. The
  last reference photo is remembered.
- **Lossless export is unavailable** while a colour match is active.

<details>
<summary>How the correction works</summary>

- Inside each box only skin-coloured pixels are used (shown with a green tint),
  so hair, eyes, teeth and background do not skew the result. Untick the option
  to use every pixel in the box instead.
- The correction is a per-channel exposure and colour balance plus a contrast
  (gamma) term. It is fitted in linear light so the video's skin matches the
  reference's average skin colour and its spread of brightness.
- A reference photo with its own colour profile (Display P3 from an iPhone,
  Adobe RGB) is converted to sRGB first, so its skin is compared as it looks.
- It is implemented as three lookup tables, which ffmpeg applies as a 1D LUT, so
  the export matches what you see.

</details>

`samples/skin_cast.mp4` is a deliberately blue, under-exposed version of
`samples/skin_reference.png`; matching the two recovers the original skin tone.

## Distortion repair

Press **D** (or "Distortion repair…" on the crop row) to open the adjustments
of RulZ Image Distortion Repair in their own window, on the frame you are
looking at. The window has that app's correction palette, canvas tools and
layout:

![The Distortion repair window: Auto perspective has straightened a building's leaning sides and the automatic crop has removed the empty corners](docs/screenshots/distortion-repair.png)

| Panel | What it does |
|---|---|
| Distortion | Manual barrel / pincushion / fisheye correction, intensity 0–100 |
| Volume deformation | Wide-angle stretch correction: horizontal/vertical (cylindrical) or diagonal (spherical) |
| Perspective | Auto (verticals & horizontals, verticals only, horizontals only), or draw 2 verticals, 2 horizontals, a rectangle or 8 points; intensity, up/down, left/right and H/V ratio |
| Reshape | Mesh warp on a 4×4 to 32×32 grid: free transform, perspective and anamorphosis modes |
| Horizon | Auto, or draw a line that should be level (or upright); angle −90° to 90° |
| Crop | Automatic crop to the largest area without empty corners (on by default), or a manual crop with an aspect ratio; a custom ratio is one number (`2.39`), `W/H` or `W:H`, between 0.01 and 100 |
| Miniature effect | Tilt-shift blur with a draggable sharp band, blur intensity and bokeh shape |

The header switch turns a panel on or off and ↺ resets it; **Reset all** clears
everything. Canvas tools (perspective lines, horizon line, reshape grid, crop,
miniature band) show their options along the bottom.

| Key or button | What it does |
| --- | --- |
| Enter, or Apply | Keep the change made with a canvas tool |
| Esc | Drop the canvas tool's change |
| Reset | Start the drawing over |
| Ctrl+Z | Undo |
| Ctrl+Y or Ctrl+Shift+Z | Redo |
| Ctrl+0 / Ctrl+1 | Fit / 1:1 view |
| Ctrl+S, or Save | Save the adjustments and close |
| Grid | Show a grid, to help you look closely |
| Show original | Compare with the uncorrected picture |
| Double-click a slider | Restore its default |

When you are done:

- **Save** closes the window and makes the adjustments part of the view: the
  preview (also while playing), frame PNGs and every export use them. A red
  "distortion repaired" label appears (its tooltip lists what is on).
- **Cancel** (or Esc) closes without saving and asks first if you changed
  anything.
- To change the adjustments, open the window again. To remove them, press
  **Clear**. Opening another video starts clean.

Good to know:

- **Reuse**: "Save to file…" writes the adjustments to a `.json` file and
  "Load from file…" reads one back. "Use last saved" loads whatever you saved
  most recently, from any video (a lens correction for your camera, say).
- **Crop box**: the main window's crop box works on the corrected picture.
  When the repair crops away empty corners, the frame gets a little smaller and
  the crop box is fitted inside it.
- **Rotation and flip**: the adjustments stay on the picture they were drawn
  on. Rotating or flipping afterwards turns the corrected picture as a whole,
  and reopening the window shows the frame the way it was turned when you made
  them.
- **Exports**: re-encode only (lossless is unavailable while the repair is on).
  Slower than a plain export: about 28 frames a second for 4K on a fast PC.
  Cuts, audio, crop, scale, colour match and frame rate work as in any NVENC
  export.
- **File names** get `_repair`: `<video>_clip_1_00-3_00_repair.mp4`,
  `<video>_<time>_f123_repair.png`.

<details>
<summary>Speed, colour and frame rate</summary>

- **How it runs**: ffmpeg decodes the clip, every frame is corrected in Python,
  and a second ffmpeg encodes it with NVENC. Reading, correcting and writing run
  at the same time.
- **Speed**: the 28 frames a second for 4K are from a PC with 12 cores. With the
  Miniature effect on, or a rotation or flip made after the adjustments, it is
  about 16.
- **Colour**: the frames go through Python as YUV 4:2:0, the form most video
  already has, with the brightness corrected at full size and the colour at half
  size, so there is no conversion to RGB and back.
- **Other formats**: 10-bit, 4:2:2 and 4:4:4 video is turned into 8-bit 4:2:0
  first, as the export would anyway. A colour match still goes through RGB in
  the encoder.
- **RGB route**: the Miniature effect (which blurs in RGB), a later rotation or
  flip, and odd frame sizes use RGB instead.
- **Colour tags**: the output keeps the source's.
- **Variable-frame-rate video** comes out at a constant rate (the source's
  average when the frame rate is "Same as source").

</details>

Automatic lens-profile correction is not available (video has no lens data);
use the manual Distortion panel.

## Fixed-length clips

Press **L** (or the Fixed length button) to pick a clip by length instead of
by In/Out marks. Type the length in **seconds** (to 0.01 s) or in **frames**;
the other box updates to match. Whichever you typed last is what gets exported
exactly (with a [video model](#frames-for-a-video-model) chosen, the boxes work
differently). A length longer than the video is clamped to the video (for that
video only: the next one gets your length back).

While fixed length is on:

<details>
<summary>What changes: the two views, the timeline box, keys and export</summary>

- The video area shows **two views**. The left one is the normal view: the frame
  at the playhead, with playback, stepping and the crop box as usual. The right
  one shows the **last frame of the clip**, so you see where it ends without
  moving the playhead.
- A red box on the timeline shows the selection. Drag it to move the clip,
  or click anywhere outside it to jump the clip start there. Clicking inside
  the box seeks within the clip. Shift-drag scrubs.
- Play, next/previous frame, next/previous keyframe, Home and End all stay
  inside the selection and stop at its last frame. Pressing play at the end
  restarts from the selection start.
- Mark In moves the selection to start at the current frame; Mark Out moves it
  to end just before the current frame (counted in whole frames, so a length
  like 2.01 s never takes the current frame in).
- A **Move clip** row appears with six buttons that mirror the playback row but
  move the selection box instead of the playhead. The playhead follows to the
  new clip start.
- The same row has **Start at playhead**, which moves the clip so it begins
  at the frame you are looking at (the I key does the same in this mode).
- **Next clip** (N) moves the selection to begin on the first frame the
  current clip does not include, so exporting, pressing N, and exporting again
  gives back-to-back clips with no overlap and no gap. When there is no room
  for another full clip it moves to the end and says so in the status bar.
- **Playhead to clip start** (Home) jumps the playhead back to the first
  frame of the selection without moving the selection.
- Export uses the selection. Lossless is still offered if both ends happen to
  land on keyframes (and no crop, flip, colour match or distortion repair is
  active); otherwise NVENC. A video model adds a condition (below).
- Crop works at the same time.

</details>

| Move clip | Button | Key |
| --- | --- | --- |
| To the start of the video | ⏮ | Ctrl+Home |
| Back one keyframe | ◀K | Ctrl+Shift+Left |
| Back one frame | ◀ | Ctrl+Left |
| Forward one frame | ▶ | Ctrl+Right |
| Forward one keyframe | K▶ | Ctrl+Shift+Right |
| To the end of the video | ⏭ | Ctrl+End |

<details>
<summary>More about the right view</summary>

- It shows its time and frame number, and follows the clip box and the length
  you type.
- It shows the same rotation, flip, colour match, distortion repair and crop box
  (the box can only be changed in the left view).
- While you drag the clip box on video with slow seeks (4K), it shows the
  keyframe before that frame until you let go.

</details>

Turning fixed length off restores your In/Out marks.

### Frames for a video model

Video models are trained at one frame rate and take only certain clip lengths.
With Fixed length on, pick the model in the **Frames for** menu and every clip
comes out with a frame count it accepts:

| Frames for         | Frame rate | Valid counts              | Shortest |
| ------------------ | ---------- | ------------------------- | -------- |
| Source video       | the clip length is set as above (the default) | | |
| Wan 2.2 14B        | 16         | 4k+1 (5, 9, ... 81, ...)  | 5        |
| Wan 2.2 5B / PAN 2 | 24         | 4k+1                      | 5        |
| LTX                | 24         | 8k+1 (9, 17, ... 121, ...) | 9       |
| MiniMax H3         | 24         | 17n+5 (5, 22, ... 124, ...) | 5      |
| Custom             | you choose | any                       | 1        |

- The frames box now counts **exported** frames, at the model's rate, and the
  seconds box shows how long they last. Typing in either box snaps to the
  nearest valid count, and the frame arrows step from one valid count to the
  next.
- The clip is re-encoded at the model's rate with exactly that many frames.
  This rate replaces the one from Preferences or the Export dialog, whose
  Frame rate box is fixed while a model is on.
- **Lossless** is offered only when the video already has that rate (a short
  clip of a 23.976 fps video counts as 24), its frame rate does not vary, and
  the cut would not end with an extra frame, on top of the usual conditions.
- After the export the app counts the frames in the file. If the count is off,
  the clip is still saved and you are told to check it (in the clip list its
  status is "saved, check").
- The sound may run a few hundredths of a second past the picture.
- If the video is too short for the count, this video gets the next lower valid
  one; if even the shortest does not fit, the model is off for this video. The
  next video gets your choice back.
- **Frames as PNG** still writes the source video's frames, one per source
  frame of the selection.
- The choice is remembered between runs. It is not part of the launcher's
  settings backup, and Preferences does not change it.

## Clip list

Mark several clips first and export them all in one go, instead of waiting for
each export before marking the next.

![The clip list beside the video: two clips already saved and one cropped clip waiting, with a strip above the timeline showing where each clip is](docs/screenshots/clip-list.png)

### Add clips

- **Add to list** (A) keeps the current selection (the In/Out marks or the
  fixed-length box) in a list to the right of the video.
- Each clip is stored with the rotation, flip, crop, "Scale to" size, colour
  match and distortion repair as they are at that moment. You can change any of
  them for the next clip without touching the ones already listed.
- With Fixed length on, pressing A and then N adds back-to-back clips. A clip
  added while a [video model](#frames-for-a-video-model) is chosen also keeps its
  frame rate and count.
- The list shows each clip's In, Out and length, what is applied to it
  ("81f" for a video model's frame count, "turned", "crop", "colour", "repair";
  hover a row for the details) and its status.
- With the keyboard: Tab to the list, choose a clip with the arrow keys, then
  Enter goes to it, Delete removes it and the Menu key opens its menu.
- A strip above the timeline bar shows where the clips are: solid red while a
  clip waits, outlined once it is saved.

### Fill with clips

**Scenes → Fill with clips…** (Ctrl+Shift+F) adds back-to-back clips of the
fixed length to the clip list in one go. It turns Fixed length on if it is off;
set the length (and a [video model](#frames-for-a-video-model)) first.

- Choose what to fill: **every scene** (needs [scene cuts](#scene-cuts), X),
  the **marked range** (your In/Out marks) or the **whole video**.
- **Gap between clips** is counted in source frames (0 by default), and
  **At most per scene/range** limits the number ("no limit" by default).
- Every clip lies wholly inside its scene or range, so none runs across a cut.
  The dialog shows how many clips it will add and how many scenes are too
  short.
- The clips get the picture settings as they are now, as with Add to list.
  Clips already listed aren't added twice.
- **Skip black and faded parts** and **Skip silent parts** leave such stretches
  out, so no clip has them. Both work with all three choices, are off each time
  the dialog opens, and the dialog shows how much is left out, for example
  "Adds 34 clips (2 scenes are too short), leaving out 12.4 s of black and
  8.0 s of silence". Clips start again at the first usable frame after a
  skipped part.

<details>
<summary>What counts as black, faded and silent, and what is read first</summary>

- **Black**: the picture is black all over, or nearly, for at least 2 frames.
  One frame is enough at the start or end of the video, or with a fade next to
  it. A night scene, or a dark picture with a few lights in it, does not count.
- **Faded**: the frames next to black in which the picture gets steadily
  brighter from it (or darker down to it), up to 3 seconds on each side. Fades
  to white and dissolves between two pictures are not covered.
- **Silent**: nothing louder than about -50 dB for at least 1 second. Shorter
  pauses stay with the sound around them, and a little is kept around each
  sound. Where there is no sound because the sound track starts late or ends
  early counts as silent.
- **Skip black** needs the video read as for [scene cuts](#scene-cuts), and
  **Skip silent** needs the sound read as for the
  [waveform](#sound-waveform). If that is missing, **Read the video** or
  **Read the sound** beside the box does it, and the box is ticked when it is
  done. A read you started goes on if you close the dialog.
- A video searched for scene cuts before 1.19.0 needs one more read for
  **Skip black**. Its cuts stay as they are.
- A video without sound can't use **Skip silent**.
- **At most per scene/range** still counts per scene or range, and the gap is
  also kept across a skipped part that is shorter than the gap.

</details>

### Export the list

- **Export list** (Ctrl+Shift+A) exports every clip that is not saved yet, one
  after another, in the background. The files go to the output folder with the
  usual names.
- It uses Quick export's encode settings (Preferences → Quick export), read when
  you press the button. A clip is cut losslessly when Quick export is allowed to
  do that and the clip qualifies; otherwise it is re-encoded with NVENC. A clip
  with a video model's frame count keeps its own rate and count.
- The status bar shows which clip is being written, with a progress bar and
  **Cancel**.
- You can keep working meanwhile: mark and add more clips (press Export list
  again to queue them), or open another video. The export goes on with the first
  video's clips.

<details>
<summary>Failed clips, cancelling and waiting</summary>

- Quick export and Export wait until the list is done, since one export runs at
  a time.
- A clip that fails is marked "failed" and the rest still export. A message at
  the end shows the first failure, and the next Export list tries the failed
  clips again.
- Cancel stops the clip being written, deletes its partial file and leaves the
  clips not written yet in the list. Closing the app does the same, and asks
  first.
- Right after opening a large video, Export list asks you to try again in a
  moment while the keyframes are still being read (the status bar says "finding
  keyframes…"): it needs them to tell which clips can be cut losslessly.

</details>

### Work with listed clips

- **Double-click** a clip to go to it: the In/Out marks (or the fixed-length
  box) and the playhead move there. This does not bring back the crop, rotation
  or other settings the clip was added with. With Fixed length on, the status
  bar tells you when the box gives another length than the clip has.
- **Change a listed clip**: select just that one, right-click it and choose
  **Load this clip's settings**. Change what you need, then right-click it and
  choose **Replace with current selection**.
  - Loading replaces the window's rotation, flip, crop, "Scale to" size, colour
    match, distortion repair and length with the clip's.
  - The replaced clip keeps its place and waits to be exported again; a file
    saved earlier is kept.
  - A queued clip, or one being written, can't be replaced, and nothing changes
    if another listed clip is already the same.
- **Remove** takes the selected clips out of the list and **Clear** empties it.
  **Clear** always asks first, and **Remove** asks when more than one clip or a
  note would be lost. Exported files are never deleted.
- **Export again** (right-click a clip) puts a saved or failed clip back in
  line. Adding a selection that is already listed does not list it twice (a
  saved one is queued again).
- **Export frames as PNG** (right-click one or more clips) writes every frame of
  each as PNG files, one after another, each with its own stored rotation, flip,
  crop, scale, colour match and repair (see
  [Saving every frame of a clip](#saving-every-frame-of-a-clip)). This does not
  change the clips' status: that is about the clip file, and nothing is exported
  to it.
- **Note…** (right-click one or more clips) gives them a text, such as what is
  seen or heard, for the captions of a
  [training dataset](#export-as-a-training-dataset). Ctrl+Enter or OK accepts,
  Esc cancels (and asks first if you changed the note). With several clips selected, the note goes to all of them. A clip
  with a note shows "note" under what is applied; hover the row to read it. You
  can edit notes while the list exports.
- **Export as dataset…** and **Save sound as WAV** (right-click one or more
  clips): see [Export as a training dataset](#export-as-a-training-dataset) and
  [Save the sound as WAV](#save-the-sound-as-wav).

### Where the list is kept

The list belongs to the video and is saved as you go. Open the video again, also
after restarting the app, and its clips are back with their status.

<details>
<summary>Storage, changed videos and old lists</summary>

- Lists are kept per user in `%LOCALAPPDATA%\SimpleCut\clip-lists` (beside the
  .ini file when `SIMPLECUT_SETTINGS_INI` is set), not next to your videos.
- A list is not loaded when the video file has changed since (another size or
  date), because its times would point at other frames. The status bar says so,
  and the old list is kept beside the new one as a `.old` file the first time
  you add a clip. The same happens with stored clips that can't be read.
- The same video can be open in two windows: each keeps the clips added in the
  other. A clip removed in one window stays in the other window's list.
- Lists saved by 1.19.2 or newer keep the colour match once instead of in every
  clip. An older version of the app leaves the colour-matched clips of such a
  list out and keeps the file as `.old`.
- Lists of videos that have been gone for 90 days are removed, and `.old` files
  90 days after they were set aside.

</details>

## Scene cuts

Find where the shots of a video change (the hard cuts between scenes), then
jump between them, mark a whole scene with one key, or put every scene in the
clip list.

![Scene cuts found on a six-scene video: amber lines on the timeline at each cut, every scene in the clip list and the third scene marked](docs/screenshots/scene-cuts.png)

- **Scene cuts** (X, also in the Scenes menu) reads the video once in the
  background and draws an amber line on the timeline at the first frame of each
  new scene. The status bar shows the progress, with **Stop**; you can keep
  working meanwhile.
- **◀S / S▶** (Page Up / Page Down) move the playhead to the previous or next
  cut. With Fixed length on they move the clip box there instead.
- **Select this scene** (Shift+X) sets In on the first frame of the scene
  under the playhead and Out where the next scene starts (Out is exclusive, so
  the clip ends on the scene's last frame). With Fixed length on, the clip box
  moves to the start of the scene.
- **Add scenes to clip list** (Ctrl+Shift+X) adds every scene as a clip, with
  the picture settings as they are now (as Add to list does). Scenes already in
  the list aren't added twice, and adding more than 25 at once asks first.
  - With In and/or Out set: only the scenes between them, cut to the marks.
  - With Fixed length on: one clip of that length at the start of every scene
    that is long enough for it; the shorter ones are left out. For more than one
    clip per scene, use [Fill with clips](#fill-with-clips).
- **Sensitivity** (Scenes menu) sets how big a change counts as a cut. Changing
  it takes effect at once, without reading the video again.
  - **Low**: only the clearest cuts.
  - **Normal**: suits most video.
  - **High**: also finds cuts between shots that look alike (same place, same
    colours).

Slow fades and dissolves are usually not found, and very fast motion or a sudden
light change can be taken for a cut; move to it with S▶ and check.

<details>
<summary>What counts as a cut, speed and storage</summary>

- A cut is a frame that differs clearly from the one before, and still differs a
  couple of frames later. Steady camera movement (pans, zooms) is not a cut, and
  neither is a camera flash or a single bad frame.
- Two cuts less than half a second apart count once (the stronger one), and
  there is none in the first or last half second (a fade-in, a title or a broken
  last frame is not a scene).
- Slow fades and dissolves have no single frame where the picture changes, which
  is why they are missed.
- A cut is usually not on a keyframe unless the encoder put one there (many do),
  so a scene clip is often re-encoded rather than cut losslessly.
- **Speed**: about 600 frames a second on 1080p H.264 on a fast PC, so a
  10-minute video at 30 fps takes about half a minute. 4K and HEVC take longer.
- **Storage**: the result is kept per video in
  `%LOCALAPPDATA%\SimpleCut\scene-cuts`, beside the clip lists, so the cuts are
  back at once when you open the video again. Like a clip list, it is not used
  when the file has changed since.
- The read also notes how bright each frame is, for **Skip black and faded
  parts** in [Fill with clips](#fill-with-clips). Results from before 1.19.0
  keep their cuts but don't have this; the Fill dialog offers to read the video
  once more.

</details>

## Sound waveform

A strip under the timeline draws the sound of the few seconds around the
playhead, so you can see where speech starts and stops, where a clap or a
bang is, and where it goes quiet, and put In and Out there.

- **Zoom**: turn the mouse wheel over the strip, between 1 second and 2 minutes.
  It shows 8 seconds at first, and the span is remembered.
- **Seek**: click or drag on the strip, as on the timeline.
- **Also drawn on it**: the In/Out range (or the fixed-length clip box), the
  scene cuts, the playhead and a ruler of seconds along the bottom.
- **Hide it**: View → Show sound waveform (W). Then nothing is read, unless you
  press **Read the sound** in [Fill with clips](#fill-with-clips).
- The first audio track is drawn. A video without sound says so on the strip.

<details>
<summary>How it is drawn, read and stored</summary>

- The playhead stays in the middle. At the start and end of the video the window
  stops and the playhead moves instead.
- The height is on a decibel scale down to -48 dB, so quiet speech still shows
  next to a loud clap. The outline is the loudest channel's peak and the
  brighter core its average level.
- The sound is read in the background when a video opens: about 10 seconds for a
  two-hour file on a fast PC, while you keep working ("Reading the sound… 42 %"
  shows on the strip).
- The result is kept per video in `%LOCALAPPDATA%\SimpleCut\waveforms`, beside
  the clip lists (a few MB for two hours of sound), so it shows at once next
  time, unless the file has changed.

</details>

## Joined recordings

When several recordings are joined into one `.ts`, `.m2ts`, `.mpg` or `.vob`
file, the clock inside the file jumps at each join. When the keyframe scan finds
such jumps, the app offers a fixed copy with one continuous clock.

- **Make fixed copy** saves an MKV next to the original (stream copy, so no
  quality is lost) and opens it. It needs about as much disk space as the
  original.
- **Keep original** goes on with the file as it is. Clips from it can lose
  frames.
- **To be asked again**: File → "Make a fixed copy…".

The original is never changed. The copy keeps the first picture track and the
sound tracks, nothing else, and leaves long pauses out. For the limits, see
[the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor-Troubleshooting#the-app-says-a-file-is-several-recordings-joined-together).

## Settings

The **Settings** menu sets the default output folder used for both clips and
frame PNGs. "Save next to source video" clears it (the default). "Open output
folder" opens the folder in Explorer. The choice is remembered between runs.

**Settings → Light mode** switches between the dark (black and red, the
default) and the light (white and red) look straight away, and is remembered.
On the very first launch the app asks once ("Choose your look"); closing that
window without choosing keeps Dark.

**Settings → Preferences…** (Ctrl+,) opens a window with five tabs:

- **Export**: codec, CQ, preset, audio handling and frame rate the Export
  dialog opens with, and whether it pre-selects Lossless when the In and Out
  points allow it.
- **Quick export**: by default Quick export uses the same settings as Export.
  Untick "Use the same settings as Export" to give it its own codec, CQ,
  preset, audio and frame rate. "Cut losslessly … when the clip allows it"
  makes Quick export stream-copy instead of re-encoding when the selection is
  keyframe-aligned and no crop, flip, colour match or distortion repair is active.
- **Crop & clip**: the aspect ratio the crop box starts locked to, and the
  default fixed clip length in seconds or frames.
- **Output**: save next to the source video or to a chosen folder.
- **Appearance**: Dark or Light (the same switch as Settings → Light mode).

OK saves everything and applies it to the current window straight away.
"Restore built-in defaults" resets the first three tabs to the shipped values
(H.264, CQ 18, p5, copy audio, 24 fps, Quick export same as Export, Free
aspect, 2.00 s) and leaves the output folder and the theme alone.

### Where settings are stored

- **Preferences**: per user in the registry, under
  `HKEY_CURRENT_USER\Software\SimpleCut`.
- **Clip lists, keyframes, scene cuts and waveforms**: in
  `%LOCALAPPDATA%\SimpleCut`.

To reset the settings (and get the first-launch prompt again), close the app and
delete that registry key. To also remove the stored clip lists, keyframes, scene
cuts and waveforms, delete the folder `%LOCALAPPDATA%\SimpleCut`. Your videos
and exported clips are not touched.

<details>
<summary>Try the app with a fresh profile (for testing)</summary>

Point the environment variable `SIMPLECUT_SETTINGS_INI` at an .ini file path;
that file is used instead of the registry, and your own preferences are left
alone. The first-launch prompt then shows again. Use a folder of its own,
because the clip lists, keyframes, scene cuts and waveforms are kept beside that
file too:

```
mkdir %TEMP%\rulz-test
set SIMPLECUT_SETTINGS_INI=%TEMP%\rulz-test\settings.ini
```

`RULZ_BACKGROUND=1` opens the window minimized, without taking the focus and
without the first-launch question (for automated tests).

</details>

## Marks and export

- **In** is the first frame of the clip.
- **Out** is *exclusive*: the clip ends just before the Out frame. This lets
  you go to a keyframe, press O, and get a clip that ends cleanly at that GOP
  boundary. Pressing O on the very last frame includes it (Out = end of video).
- A lone mark works too, as the timeline shades it: In alone exports from In
  to the end of the video, Out alone from the start to Out.
- Clip names count In and Out from the first frame, as the app shows them
  (MPEG-TS clocks often start at 1.4 s or later).

### Lossless

Offered when In and Out are both keyframes (or the start/end of the file) and no
crop, scale, flip, colour match or distortion repair is active. All streams are
stream-copied with no re-encoding, into the same container type as the source.

Cuts land exactly on In and Out in MP4, MOV, MKV, WebM, MPEG-TS, FLV and AVI,
with these exceptions:

- **One extra frame**: in some video (open GOPs) the clip has to keep the frame
  at Out. In MP4 and MOV (also M4V and 3GP) that frame is hidden, and the clip
  plays exactly from In to Out. The other types can't hide it. The Export dialog
  and the "Saved" message say so.
- **From an AVI**: the clip keeps that extra frame also when saved as MP4 or MOV,
  and the Export dialog keeps its note for those names. Use NVENC if the frame
  matters.
- **AVI with B-frames (H.264 or HEVC)**: such a file does not say in which order
  its frames are shown, so preview and clip can be a few frames off. For exact
  cuts, remake it as MP4 or MKV from the original.
- **WMV with B-frames**: can be cut losslessly only from the first frame. Use
  NVENC otherwise.
- **H.264 or HEVC in an AVI with an old ffmpeg** (for HEVC this can be a version
  6): the clip can lose its last few frames. Update ffmpeg or use NVENC.

<details>
<summary>Open GOPs, AVI and old ffmpeg, dropped tracks, audio at the start</summary>

- **Open GOPs** (HEVC from x265 by default, MPEG-2, some H.264): the last few
  frames before a keyframe can't be shown without that keyframe, so when Out is
  on such a keyframe it has to stay in the file.
- **H.264 and HEVC in an AVI**: an AVI doesn't store when each frame is shown, so
  the app works that out from the video with ffmpeg. An ffmpeg too old for that,
  which for HEVC can be a version 6, still loses those last frames.
- **Dropped tracks**: when the output can't hold one of the source's tracks (ASS
  subtitles saved as .mp4, an iPhone metadata track), the cut is retried with
  only the video and audio, and the "Saved" message says so.
- **Audio at the start**: audio packets do not line up exactly with video
  keyframes, so a lossless clip may begin with a few milliseconds of audio
  before the first video frame. A/V sync is preserved.

</details>

### Re-encode with NVENC

Any other selection is re-encoded with **NVENC** (h264, hevc, or av1) to MP4.
Cut points are frame-accurate.

- **Quality**: the CQ value (lower = better; default 18, 18–24 is typical).
- **Audio**: copied when MP4-compatible, otherwise converted to AAC.
- **Frame rate**: defaults to **24**. "Same as source" keeps the original timing.
  Picking or typing a rate (24, 30, 60, 24000/1001, 48, ...) resamples the clip
  by duplicating or dropping frames. NTSC presets use exact fractions, so 23.976
  is really 24000/1001. Audio is unaffected. With Fixed length and a
  [video model](#frames-for-a-video-model) the rate is fixed to the model's.
- **Keyframes**: one every second, so the clips step and cut cleanly when opened
  again.

<details>
<summary>Fix a clip that shows the wrong length</summary>

NVENC exports seek the source to the keyframe before the cut and trim precisely
on the output side, so a copied audio track contains only the clip's audio.
Trimming on the input side alone keeps every audio packet from the keyframe
onward, hidden by an edit list, and players such as MPC-HC and Windows Explorer
then report the clip as far longer than it is.

If you have clips exported before this fix, this repairs one without touching
the video:

```
ffmpeg -i clip.mp4 -map 0 -c:v copy -c:a aac -b:a 192k -movflags +faststart clip_fixed.mp4
```

</details>

### File name and safety

- The Export dialog suggests a file name that is not taken yet and asks before
  replacing an existing file. Switching between Lossless and Re-encode keeps the
  folder and name you typed; only the extension follows the mode.
- It refuses a folder that does not exist, and names with `<` `>` `:` `"` `|`
  `?` or `*`.
- It refuses to write over the source video (also when the path differs only in
  letter case).
- Cancel or a failed export leaves an existing file as it was: the clip is
  written as `<name>.partial<ext>` first and only replaces that file once it is
  complete. An export that wrote no picture counts as failed.
- Export, Quick export and Frames as PNG ask first when the video file has
  changed on disk since you opened it. Export list marks a clip from such a file
  as failed.

### Quick export

**Quick export** (Ctrl+Shift+E) skips the dialog. It exports the current
selection (In/Out marks or the fixed-length box), or the **whole video** when
nothing is selected, straight to the output folder.

- **Settings**: the default NVENC settings from Preferences (out of the box:
  H.264, CQ 18, preset p5, 24 fps, audio copied when MP4-compatible). With Fixed
  length and a [video model](#frames-for-a-video-model), the model's rate and
  frame count are used instead of the frame rate setting. A clip shorter than one
  frame at the chosen rate keeps the video's own rate, and the app says so.
- **Picture**: the current rotation, flip, crop, scale, colour match and
  distortion repair are applied.
- **Lossless**: only when the Quick export tab in Preferences allows it and the
  clip qualifies; otherwise it re-encodes.
- **Progress** and a Cancel button appear in the status bar. Cancel deletes the
  partial file.
- **Name**: like a normal export (`_clip_full` for the whole video). An existing
  name gets a numeric suffix rather than being overwritten.

## Export as a training dataset

Write listed clips as numbered MP4 files, each with a caption file beside it,
ready for training a video model.

- **File → Export list as dataset…** takes all clips of the list. Right-click →
  **Export as dataset…** takes the selected clips, in list order.
- The dialog asks for a **folder** (made on export if it is missing), a **Name
  prefix** and a **Trigger text**. It shows how many clips there are, the first
  and last file name, the first clip's caption, and how many clips get no
  caption file. All three fields are remembered.
- **Files**: `<prefix>_0001.mp4` and `<prefix>_0001.txt`. Numbers go on after
  the highest one any file or folder with that prefix already has in the folder.
  Nothing is overwritten.
- **Caption**: the trigger text, then the clip's **Note…**, joined with ", "
  (only a space if the trigger ends in punctuation). With only one of them, that
  one. With neither, no `.txt` is written.
- **Video**: always MP4 with the first video track and the first sound track,
  with each clip's own picture settings and Quick export's encode settings,
  including a [video model](#frames-for-a-video-model)'s frame count. A clip is
  copied without re-encoding only when Quick export allows lossless and every
  frame in the file is a frame of the clip, with the sound in step. Otherwise it
  is re-encoded.
- It runs in the background with progress and **Cancel**, one export at a time.
  A clip that fails leaves no files and the rest still run. Cancel keeps the
  clips already written. The clips' status in the list does not change.

<details>
<summary>When a clip is copied, and name rules</summary>

- A copy needs H.264, HEVC or AV1 video, sound that MP4 can take (or no sound),
  no rotation or flip, and no hidden or extra frame. Clips from AVI are always
  re-encoded. If a copy does not come out right, the clip is re-encoded instead.
- The prefix must not be empty, contain `< > : " / \ | ? *`, start or end with
  a space, end with a dot, or be a Windows device name such as `con`.
- Caption files are UTF-8. Line breaks in a note become spaces.

</details>

## Save the sound as WAV

- **File → Save sound as WAV** saves the sound of the selection (In/Out marks, a
  lone mark, or the fixed-length box). In the clip list, right-click clips and
  choose **Save sound as WAV**.
- No dialog. The file goes to the output folder, named like the clip with
  `.wav` (without `_crop` or `_repair`). Nothing is overwritten.
- **Format**: the first sound track as 16-bit PCM, with the source's sample rate
  and channels.
- **Length**: exactly the clip's length, starting at In, in step with the
  picture. Where the video has no sound, the file has silence.
- It runs in the background with progress and **Cancel**.
- MiniMax H3 training uses only the first 15.083 s of a sound file. A longer one
  is still saved, and the message at the end says so.
- A video without sound can't use it; the menu item's tooltip says why.

## Layout

| Path | What it holds |
| --- | --- |
| `main.py` | Starts the app |
| `simplecut/app.py` | Main window and Export dialog |
| `simplecut/probe.py` | ffprobe wrapper, keyframe list |
| `simplecut/decoder.py` | PyAV frame-accurate decode/seek/step |
| `simplecut/playlist.py` | The videos that Next video and Previous video step through |
| `simplecut/timeline.py` | Timeline widget (marks, fixed-length box) |
| `simplecut/cropview.py` | Video preview with interactive crop box |
| `simplecut/export.py` | ffmpeg command builder and async job |
| `simplecut/framegrid.py` | The video models' frame rates and valid frame counts |
| `simplecut/fill.py` | Fill with clips: where the clips start, and its dialog |
| `simplecut/skip.py` | Fill with clips: the black, faded and silent stretches it can leave out |
| `simplecut/mp4edit.py` | Hides the extra last frame of a lossless MP4/MOV cut with the edit list |
| `simplecut/frames.py` | Every frame of a clip as PNG: names, size estimate and the background run |
| `simplecut/joins.py` | Joined recordings: finding the parts of a file and the copy with one continuous clock |
| `simplecut/scenes.py` | Scene-cut detection: the scan, picking cuts, storage |
| `simplecut/waveform.py` | The sound waveform: reading the envelope, its storage and the strip under the timeline |
| `simplecut/keyframes.py` | Storage of a video's keyframe scan |
| `simplecut/npzcache.py` | Per-video result files shared by scene cuts, the waveform and the keyframes (tied to the file's size and date) |
| `simplecut/cliplist.py` | The clip list: entries, their per-video storage, the background batch export and the list panel |
| `simplecut/dataset.py` | Training dataset export: file names, captions, copy or re-encode, and the background run |
| `simplecut/datasetdialog.py` | The windows for a clip's note and for the dataset export |
| `simplecut/filesrun.py` | The background run that dataset and WAV export share; it never replaces a file |
| `simplecut/sound.py` | Save sound as WAV: the exact length and position of the sound, and the background run |
| `simplecut/colormatch.py` | Skin-tone matching maths and dialog |
| `simplecut/repair/` | Distortion repair. `core/` and `ui/` are copies of RulZ Image Distortion Repair's modules (same file names), `window.py` is the adjustments window, `pipeline.py` applies saved adjustments to frames, `export.py` is the decode → correct → encode export |
| `simplecut/defaults.py` | Stored preferences and the Preferences window |
| `simplecut/theme.py` | RulZ name, logo assets and the dark and light themes |
| `simplecut/assets/` | Logo, icon and theme images |
| `packaging/` | Windows release build script and the notices shipped in the zip |
| `samples/` | Sample files: a test pattern, and the colour match example |
| `tests/` | Automated tests |

## License

The source code is released under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License. All rights are
reserved. The logo files are `simplecut/assets/logo_dark.png`,
`simplecut/assets/logo_light.png` and `simplecut/assets/icon256.png`. They
may not be reused in other projects. If you fork or redistribute this
project, remove or replace the RulZ branding. See
[simplecut/assets/LOGO-NOTICE.md](simplecut/assets/LOGO-NOTICE.md).
