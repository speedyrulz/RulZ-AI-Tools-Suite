![RulZ](simplecut/assets/logo_light.png)

# RulZ Simple Video Clip Extractor

A small Windows video trimmer: frame-accurate stepping, keyframe navigation,
In/Out marks, and export either **lossless** (stream copy, when In and Out are
on keyframes) or **re-encoded with NVIDIA NVENC** to MP4. A
[clip list](#clip-list) collects several clips of a video and exports them in
one go, and [scene cuts](#scene-cuts) finds where the shots of a video change,
so each scene can be marked or listed with one key. A
[sound waveform](#sound-waveform) under the timeline shows speech, claps and
silence around the playhead while you place In and Out. The
[Distortion repair](#distortion-repair) window brings the lens, perspective and
horizon corrections of RulZ Image Distortion Repair to every clip and frame you
export. Recordings joined into one .ts, .m2ts, .mpg or .vob file (their clock
jumps at the join) are found when the video opens, and the app offers a fixed
copy (stream copy into MKV, next to the original) with one continuous clock.

| Dark | Light |
| --- | --- |
| ![RulZ Simple Video Clip Extractor in the dark theme, with a 16:9 crop box and a 2.5 second fixed-length selection: the frame at the playhead on the left, the clip's last frame on the right](docs/screenshots/main-dark.png) | ![The same view in the light theme](docs/screenshots/main-light.png) |

| Choose your look (first launch) | Export dialog | Match colour to a reference photo |
| --- | --- | --- |
| ![First-launch prompt with Dark and Light cards](docs/screenshots/choose-your-look.png) | ![Export dialog offering a lossless cut between two keyframes](docs/screenshots/export-dialog.png) | ![Skin-tone colour match dialog with a drawn sample face](docs/screenshots/colour-match.png) |

## Download

Grab the latest `RulZ-Simple-Video-Clip-Extractor-v*-win64.zip` from the
[Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases),
unzip it anywhere and run `RulZ Clip Extractor.exe`. No Python is needed, but
ffmpeg and ffprobe must be on your PATH (see below).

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
dependencies from `requirements.txt` (PySide6, PyAV, numpy, OpenCV), and starts
the app. When `requirements.txt` changes (an update added a package), the next
start installs it.
You can also pass a video: `run.bat "C:\path\to\video.mp4"`.

Manual alternative:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Controls

| Action              | Button | Key           |
| ------------------- | ------ | ------------- |
| Open a video (or drop it on the window) | | Ctrl+O |
| Next video          |        | Ctrl+Page Down |
| Previous video      |        | Ctrl+Page Up  |
| Go to start         | ⏮      | Home          |
| Previous scene cut  | ◀S     | Page Up       |
| Previous keyframe   | ◀K     | Shift+Left    |
| Previous frame      | ◀      | Left          |
| Play / pause        | ▶      | Space         |
| Loop on / off       | Loop   | P             |
| Mute                | 🔊     | M             |
| Next frame          | ▶      | Right         |
| Next keyframe       | K▶     | Shift+Right   |
| Next scene cut      | S▶     | Page Down     |
| Go to end           | ⏭      | End           |
| Mark In             |        | I             |
| Mark Out            |        | O             |
| Export              |        | Ctrl+E        |
| Every frame of the selection as PNG | Frames as PNG | Ctrl+P |
| Preferences         |        | Ctrl+,        |
| Quick export        |        | Ctrl+Shift+E  |
| Add selection to the clip list | | A        |
| Export the clip list |       | Ctrl+Shift+A  |
| Find scene cuts     | Scene cuts | X         |
| Mark the scene at the playhead | | Shift+X  |
| Add every scene to the clip list | | Ctrl+Shift+X |
| Fill with clips     |        | Ctrl+Shift+F  |
| Show or hide the sound waveform | | W       |
| Open last export    |        | Ctrl+Shift+O  |
| Save frame as PNG   | 💾     | S             |
| Rotate 90° clockwise |       | R             |
| Flip horizontally   |        | F             |
| Close video         |        | Ctrl+W        |
| Quit                |        | Ctrl+Q        |
| Toggle crop box     |        | C             |
| Toggle fixed length |        | L             |
| Match colour to reference photo | | B        |
| Distortion repair   |        | D             |
| Move clip box (fixed length) |  | Ctrl + the playback keys |
| Next clip (fixed length) |   | N             |

Playback has sound. The speaker button mutes (M) and the slider next to it
sets the volume; both are remembered between runs. During playback the audio
is the master clock and the video frames follow it, so they stay in sync.
Files without an audio track play against a wall clock. Frame stepping and
scrubbing are silent.

Click or drag on the timeline to seek. Light ticks on the timeline are
keyframes. A red "● keyframe" tag shows next to the time when the current
frame is a keyframe. The In/Out range is shaded dark red, with a white IN and
a red OUT marker.

A video shows as soon as it opens; the keyframes are found in the background
(about a second per 400 MB) and the status bar says "finding keyframes…" until
then. Keyframe stepping and lossless export become available when the scan is
done. On video where an exact seek is slow (typically 4K), dragging along the
timeline or dragging the fixed-length box shows the nearest earlier keyframe
while the mouse moves and the exact frame as soon as you let go.

The preview converts colours the way players do: with the video's own colour
matrix, and BT.709 for untagged video from 720 lines up.

## Loop

The **Loop** button beside the speaker button (P) plays a range over and over,
and is remembered between runs. With Fixed length on it loops the clip box;
otherwise from In to Out (In alone runs to the end, Out alone from the start);
with nothing marked, the whole video. The last frame shown is the last frame of
the clip, as Out is exclusive. Play starts at the start of the range if the
playhead is outside it or on its last frame. Moving the box or the marks while
it plays counts at once. A range of one frame does not loop.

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

Press **S** (or the "Save frame PNG" button) to write the current frame at
full source resolution as a PNG. It saves immediately, with no dialog, as
`<video name>_<timecode>_f<frame>.png` in the output folder (with `_repair`
added while a distortion repair is on, and `_crop` while the crop is on); an
existing name gets a `_1`, `_2`, ... suffix instead of being overwritten. The
PNG is compressed in the background, so the app stays responsive on 4K frames;
the status bar shows the saved path when it is written.

Non-square-pixel video (HDV 1440×1080, DVD) is shown, cropped and saved in
its stored pixels, so it looks horizontally squeezed; re-encoded exports keep
the source's pixel aspect flag, except distortion-repair exports, which come
out with square pixels (squeezed the same way).

## Saving every frame of a clip

Select a clip (In/Out marks, a lone mark, or the fixed-length box) and press
**Ctrl+P** (or the "Frames as PNG" button, or File → "Save every frame as
PNG…") to write every frame of it as a PNG. In the clip list, right-click clips
and choose "Export frames as PNG" to do the same for each of them.

- **What is written**: one PNG per source frame from In (included) to Out (not
  included), nothing dropped and nothing repeated. There is no frame-rate
  change, so neither Quick export's 24 fps default nor a
  [video model](#frames-for-a-video-model) applies here; variable-rate video
  gives each frame it really has, in order.
- **Where**: a new folder in the output folder per clip, named
  `<video name>_<In timecode>_f<In frame>_frames` (with `_repair` and `_crop`
  added when those are on; an existing folder gets `_1`, `_2`, ... instead of
  being reused). The files in it are `<video name>_f000030.png`, numbered by
  each frame's place in the video, so a clip from frame 30 starts at `f000030`.
  In variable-frame-rate video the files are numbered one after another from
  that first number, so later names can differ from the S key's (which counts
  by time), and the frame count asked about is an estimate. The colours are the ones the S key's PNG has.
- **Picture settings**: the same as a clip export: rotation, flip, crop,
  "Scale to" size, colour match and distortion repair. From the button or
  Ctrl+P they are the ones set now; from the clip list, each clip's own.
- **Before it starts** the app asks, showing the number of frames, a rough
  disk size (PNG files of long clips or 4K video can take many gigabytes, and a
  warning appears when the drive does not have the room) and the folder name.
  Cancel there and nothing happens.
- **While it runs**, the status bar shows a progress bar and **Cancel**, as for
  Quick export; one export runs at a time, so Quick export and Export list wait
  (and the other way round). Cancelling, a failure, or closing the app removes
  the PNG files that clip had written (only those, and the folder if it is then
  empty); folders of clips that were already finished are kept. When several
  clips run and one fails, the rest still run and a message at the end shows
  the first failure.
- **Speed**: the video is decoded on the CPU, not the graphics card. A clip
  with distortion repair is slower, because every frame goes through the
  repair in Python before it is written.

## Rotation and flip

Press **R** (or the Rotate button) to turn the picture 90° clockwise; each
press adds another 90° and the fourth press returns to upright. Press **F**
(or the Flip button) to mirror the picture left-to-right. Both always act on
what you see on screen, in any order: rotate always turns the current view
clockwise and flip always mirrors the current view. The label next to the
buttons shows the added rotation, whether the view is mirrored, and the
file's own rotation flag if it has one. Both
reset when a new file is opened. Sources that carry their own rotation flag
(phone recordings) are shown upright automatically.

Exports keep the rotation and flip:

- **Frame PNG**: pixels are rotated and mirrored.
- **NVENC re-encode**: rotation and flip are baked into the pixels.
- **Lossless**: pixels cannot change without re-encoding. Rotation alone is
  written as a display-rotation flag in the container (MP4, MOV, MKV, WebM),
  which every mainstream player honors. MPEG-TS (.ts, .m2ts, .mts), AVI and
  FLV have no such flag, so a rotated lossless cut of those is saved as MKV
  (the export dialog says so, and refuses a .ts/.avi/.flv name for it). An
  AVI with B-frames (many DivX/Xvid and H.264 AVIs) stores no timestamps that
  MKV can take, so rotating one needs NVENC. A flip
  has no reliably honored flag, so lossless is unavailable while the view is
  mirrored; use NVENC.

## Open last export

**Open last export** (button beside Quick export, or File → Open last export,
Ctrl+Shift+O) closes the current video and opens the file most recently
written by Export or Quick export. It is remembered between runs. If that file
has been moved or deleted, it greys out (checked at start, after each export
and when you use it).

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
rotation) are shown above the box and in the crop panel.

- **Aspect** locks the box shape: Free, 16:9, 9:16, 4:3, 3:4, 1:1, 21:9,
  2.39:1, 3:2, 2:3, or Custom (type `W:H`, e.g. `5:4`, or a decimal).
  Picking another aspect grows the box to the largest one of that shape that
  fits the frame, as close as the frame allows to where the box was (a 9:16
  box at the left edge becomes the 1:1 box at the left edge). Free keeps the
  box as it is.
- **Output**: "Crop size" exports the box at its native pixel size. "Scale to"
  lets you type an output width and height; the box is then locked to that
  shape. With an aspect preset chosen, editing one dimension fills in the other.
- Rotating the video rotates the box with it (and flips the aspect, so 16:9
  becomes 9:16).
- Crop and scale need re-encoding, so the export dialog only offers NVENC
  while the crop is on. Frame PNGs are cropped (and scaled) too.
- The filter order on export is rotate, flip, crop, colour match, scale, then
  frame-rate change. A lower frame rate runs right after the crop instead, so
  the later steps see fewer frames.
- **Settings → Keep crop and length for the next video** (off by default,
  remembered) carries the crop box with its Aspect choice, the "Scale to" size
  and Fixed length to the next video you open, also after Close video. It does
  not carry rotation, flip, colour match or distortion repair. Another frame
  size gets a box of the same shape, about as large for that frame and at the
  same place in it. The crop is not carried if the picture was rotated, flipped
  or repaired; the status bar says so. No crop or Fixed length setup is kept
  when you quit the app.

## Match colour to a reference photo

Stop on a frame that shows the person, press **B** (or "Match colour…" on
the crop row) and choose a reference photo of the same person (JPEG, PNG,
HEIC and most other formats). Drag a box over the person's skin in each
image, face or cheek works best. Inside each box only skin-coloured pixels are
used (shown with a green tint), so hair, eyes, teeth and background do not
skew the result; untick the option to use every pixel in the box instead. No
box means the whole image. The Result panel shows the corrected frame live and
the line below shows the skin averages before, in the reference, and after.

The correction is a per-channel exposure and colour balance plus a contrast
(gamma) term, fitted in linear light so the video's skin matches the
reference's average skin colour and its spread of brightness. "Match
contrast" turns the gamma term off and keeps only the balance, and
**Strength** blends between the original and the full correction (at 0 % there
is nothing to apply, and Apply leaves the video uncorrected). A reference
photo with its own colour profile (Display P3 from an iPhone, Adobe RGB) is
converted to sRGB first, so its skin is compared as it looks.

Apply makes the correction part of the view: the preview, frame PNGs and every
export use it. It is implemented as three lookup tables, which ffmpeg applies
as a 1D LUT, so the export matches what you see. Lossless export is
unavailable while it is active. "Clear" removes it, and opening another
video starts clean. The last reference photo is remembered.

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
| Crop | Automatic crop to the largest area without empty corners (on by default), or a manual crop with an aspect ratio |
| Miniature effect | Tilt-shift blur with a draggable sharp band, blur intensity and bokeh shape |

The header switch turns a panel on or off and ↺ resets it; **Reset all**
clears everything. Canvas tools (perspective lines, horizon line, reshape grid,
crop, miniature band) show their options along the bottom: **Enter** or Apply
keeps the change, **Esc** drops it, and Reset starts the drawing over. Ctrl+Z /
Ctrl+Y (or Ctrl+Shift+Z) undo and redo, "Show original" compares, Fit / 1:1
(Ctrl+0 / Ctrl+1) and Grid help you look closely. Double-click a slider to
restore its default.

**Save** closes the window and makes the adjustments part of the view: the
preview (also while playing), frame PNGs and every export use them, and a red
"distortion repaired" label appears (its tooltip lists what is on). Open the
window again to change them, or press **Clear** to remove them. **Cancel** (or
Esc) closes without saving and asks first if you changed anything. Opening
another video starts clean.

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
- **Exports**: re-encode only (lossless is unavailable while the repair is
  on). ffmpeg decodes the clip, every frame is corrected in Python, and a
  second ffmpeg encodes it with NVENC; cuts, audio, crop, scale, colour match
  and frame rate work as in any NVENC export. It is slower than a plain export:
  about 28 frames a second for 4K on a fast PC (12 cores), or about 16 with
  the Miniature effect on or a rotation or flip made after the adjustments.
  The frames go through Python as YUV 4:2:0, the form most video already has,
  with the brightness corrected at full size and the colour at half size, so
  there is no conversion to RGB and back (10-bit, 4:2:2 and 4:4:4 video is
  turned into 8-bit 4:2:0 first, as the export would anyway, and a colour
  match still goes through RGB in the encoder); reading, correcting and
  writing run at the same time. The Miniature effect, which blurs in RGB, a
  later rotation or flip, and odd frame sizes use the RGB route. The output keeps the
  source's colour tags. Variable-frame-rate video comes out at a constant rate
  (the source's average when the frame rate is "Same as source").
- File names get `_repair`: `<video>_clip_1_00-3_00_repair.mp4`,
  `<video>_<time>_f123_repair.png`.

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

- The video area shows **two views**. The left one is the normal view: the
  frame at the playhead, with playback, stepping and the crop box as usual.
  The right one shows the **last frame of the clip** as it is selected now,
  with its time and frame number, so you see where the clip ends without
  moving the playhead. It follows the clip box and the length you type, and
  shows the same rotation, flip, colour match, distortion repair and crop box
  (the box can only be changed in the left view). While you drag the clip box
  on video with slow seeks (4K), it shows the keyframe before that frame until
  you let go.
- A red box on the timeline shows the selection. Drag it to move the clip,
  or click anywhere outside it to jump the clip start there. Clicking inside
  the box seeks within the clip. Shift-drag scrubs.
- Play, next/previous frame, next/previous keyframe, Home and End all stay
  inside the selection and stop at its last frame. Pressing play at the end
  restarts from the selection start.
- Mark In moves the selection to start at the current frame; Mark Out moves it
  to end just before the current frame (counted in whole frames, so a length
  like 2.01 s never takes the current frame in).
- A **Move clip** row appears with six buttons that mirror the playback row
  but move the selection box instead of the playhead: to the start of the
  video, back one keyframe, back one frame, forward one frame, forward one
  keyframe, to the end of the video. The shortcuts are the playback ones with
  Ctrl held: Ctrl+Home, Ctrl+Shift+Left, Ctrl+Left, Ctrl+Right,
  Ctrl+Shift+Right, Ctrl+End. The playhead follows to the new clip start.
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

- **Add to list** (A) keeps the current selection (the In/Out marks or the
  fixed-length box) in a list to the right of the video. Each clip is stored
  with the rotation, flip, crop, "Scale to" size, colour match and distortion
  repair as they are at that moment, so you can change any of them for the
  next clip without touching the ones already listed. With Fixed length on,
  pressing A and then N adds back-to-back clips. A clip added while a
  [video model](#frames-for-a-video-model) is chosen also keeps its frame rate
  and count.
- The list shows each clip's In, Out and length, what is applied to it
  ("81f" for a video model's frame count, "turned", "crop", "colour",
  "repair"; hover a row for the details) and its status. A strip above the timeline bar shows where the clips are: solid red
  while a clip waits, outlined once it is saved.
- **Export list** (Ctrl+Shift+A) exports every clip that is not saved yet, one
  after another, in the background. The encode settings are Quick export's
  (Preferences → Quick export), read when you press the button, and the files
  go to the output folder with the usual names. A clip is cut losslessly when
  Quick export is allowed to do that and the clip qualifies; otherwise it is
  re-encoded with NVENC. The status bar shows which clip is being written,
  with a progress bar and **Cancel**. A clip with a video model's frame count
  keeps its own rate and count, so Quick export's frame rate does not apply to
  it.
- You can keep working while the list exports: mark and add more clips (press
  Export list again to queue them), or open another video. The export goes on
  with the first video's clips. Quick export and Export wait until the list
  is done, since one export runs at a time.
- A clip that fails is marked "failed" and the rest still export; a message
  at the end shows the first failure, and the next Export list tries the
  failed clips again. Cancel stops the clip being written, deletes its partial
  file and leaves the clips not written yet in the list. Closing the app does
  the same.
- Double-click a clip to go to it: the In/Out marks (or the fixed-length box)
  and the playhead move there. This does not bring back the crop, rotation or
  other settings the clip was added with. With Fixed length on, the status bar
  tells you when the box gives another length than the clip has.
- To change a listed clip, select just that one, right-click it and choose
  **Load this clip's settings**. This replaces the window's rotation, flip,
  crop, "Scale to" size, colour match, distortion repair and length with the
  clip's. Change what you need, then right-click it and choose **Replace with
  current selection**. The clip keeps its place and waits to be exported again;
  a file saved earlier is kept. A queued clip, or one being written, can't be
  replaced, and nothing changes if another listed clip is already the same.
- **Remove** takes the selected clips out of the list and **Clear** empties
  it; exported files are never deleted. Right-click a clip for "Export again",
  which puts a saved or failed clip back in line. Adding a selection that is
  already listed does not list it twice (a saved one is queued again).
- Right-click one or more clips and choose **Export frames as PNG** to write
  every frame of each as PNG files (see "Saving every frame of a clip"), one
  after another, each with its own stored rotation, flip, crop, scale, colour
  match and repair. This does not change the clips' status: that is about the
  clip file, and nothing is exported to it.
- The list belongs to the video and is saved as you go: open the video again,
  also after restarting the app, and its clips are back with their status.
  Lists are kept per user in `%LOCALAPPDATA%\SimpleCut\clip-lists` (beside the
  .ini file when `SIMPLECUT_SETTINGS_INI` is set), not next to your videos. A
  list is not loaded when the video file has changed since (another size or
  date), because its times would point at other frames; the status bar says
  so, and the old list is kept beside the new one as a `.old` file the first
  time you add a clip. The same happens with stored clips that can't be read.
  Lists of videos that have been gone for 90 days are removed.
- Right after opening a large video, Export list asks you to try again in a
  moment while the keyframes are still being read (the status bar says
  "finding keyframes…"): it needs them to tell which clips can be cut
  losslessly.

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

## Scene cuts

Find where the shots of a video change (the hard cuts between scenes), then
jump between them, mark a whole scene with one key, or put every scene in the
clip list.

![Scene cuts found on a six-scene video: amber lines on the timeline at each cut, every scene in the clip list and the third scene marked](docs/screenshots/scene-cuts.png)

- **Scene cuts** (X, also in the Scenes menu) reads the video once in the
  background and draws an amber line on the timeline at the first frame of
  each new scene. The status bar shows the progress, with **Stop**; you can
  keep working meanwhile. It reads about 600 frames a second on 1080p H.264 on
  a fast PC, so a 10-minute video at 30 fps takes about half a minute; 4K and
  HEVC take longer.
- The result is kept per video (in `%LOCALAPPDATA%\SimpleCut\scene-cuts`,
  beside the clip lists), so the cuts are back at once when you open the video
  again. Like a clip list, it is not used when the file has changed since.
- **◀S / S▶** (Page Up / Page Down) move the playhead to the previous or next
  cut. With Fixed length on they move the clip box there instead.
- **Select this scene** (Shift+X) sets In on the first frame of the scene
  under the playhead and Out where the next scene starts (Out is exclusive, so
  the clip ends on the scene's last frame). With Fixed length on, the clip box
  moves to the start of the scene.
- **Add scenes to clip list** (Ctrl+Shift+X) adds every scene as a clip, with
  the picture settings as they are now (as Add to list does). With In and/or
  Out set, only the scenes between them, cut to the marks. With Fixed length
  on, it adds one clip of that length at the start of every scene that is long
  enough for it and leaves out the shorter ones. Scenes already in the list
  aren't added twice, and adding more than 25 at once asks first. For more
  than one clip per scene, use [Fill with clips](#fill-with-clips).
- **Sensitivity** (Scenes menu: Low, Normal, High) sets how big a change
  counts as a cut. Normal suits most video; High also finds cuts between
  shots that look alike (same place, same colours); Low only the clearest
  ones. Changing it takes effect at once, without reading the video again.
- What counts: a cut is a frame that differs clearly from the one before, and
  still differs a couple of frames later. Steady camera movement (pans,
  zooms) is not a cut, and neither is a camera flash or a single bad frame.
  Two cuts less than half a second apart count once (the stronger one), and
  there is none in the first or last half second (a fade-in, a title or a
  broken last frame is not a scene).
- Limits: slow fades and dissolves have no single frame where the picture
  changes and are usually not found. Very fast motion or a sudden light
  change can be taken for a cut; move to it with S▶ and check. A cut is
  usually not on a keyframe unless the encoder put one there (many do), so a
  scene clip is often re-encoded rather than cut losslessly.

## Sound waveform

A strip under the timeline draws the sound of the few seconds around the
playhead, so you can see where speech starts and stops, where a clap or a
bang is, and where it goes quiet, and put In and Out there.

- It shows 8 seconds at first, with the playhead in the middle (at the start
  and end of the video the window stops and the playhead moves instead).
  Turn the mouse wheel over the strip to zoom between 1 second and 2
  minutes; the span is remembered.
- Click or drag on the strip to seek, as on the timeline. The In/Out range
  (or the fixed-length clip box), the scene cuts and the playhead are drawn
  on it, with a ruler of seconds along the bottom.
- The height is on a decibel scale down to -48 dB, so quiet speech still
  shows next to a loud clap. The outline is the loudest channel's peak and
  the brighter core its average level.
- The sound is read in the background when a video opens: about 10 seconds
  for a two-hour file on a fast PC, while you keep working ("Reading the
  sound… 42 %" shows on the strip). The result is kept per video (in
  `%LOCALAPPDATA%\SimpleCut\waveforms`, beside the clip lists, a few MB for
  two hours of sound), so it shows at once next time, unless the file has changed.
- **View > Show sound waveform** (W) hides the strip; then nothing is read.
- The first audio track is drawn. A video without sound says so on the strip.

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

Preferences are stored per user in the registry under
`HKEY_CURRENT_USER\Software\SimpleCut`. To try the app with a fresh profile
without touching them (for testing, or to see the first-launch prompt again),
point the environment variable `SIMPLECUT_SETTINGS_INI` at an .ini file
path; that file is used instead.

## Marks and export

- **In** is the first frame of the clip.
- **Out** is *exclusive*: the clip ends just before the Out frame. This lets
  you go to a keyframe, press O, and get a clip that ends cleanly at that GOP
  boundary. Pressing O on the very last frame includes it (Out = end of video).
- A lone mark works too, as the timeline shades it: In alone exports from In
  to the end of the video, Out alone from the start to Out.
- If In and Out are both keyframes (or the start/end of the file), the export
  dialog offers **Lossless**: all streams are stream-copied with no
  re-encoding, into the same container type as the source. Cuts land exactly
  on In and Out in MP4, MOV, MKV, WebM, MPEG-TS, FLV and AVI, with one
  exception. In video with open GOPs (HEVC from x265 by default, MPEG-2, some
  H.264) the last few frames before a keyframe can't be shown without that
  keyframe, so when Out is on such a keyframe it has to stay in the file. In
  MP4 and MOV (also M4V and 3GP) it is hidden, and the clip plays exactly from
  In to Out. The other types can't hide a frame, so the clip ends with one
  extra frame, the one at Out; the export dialog and the "Saved" message say
  so. (An AVI doesn't store when each frame is shown, so for H.264 and HEVC in
  an AVI the app works that out from the video with ffmpeg. An ffmpeg too old
  for that, which for HEVC can be a version 6, still loses those frames.)
  When the output can't hold one of the source's tracks (ASS subtitles saved
  as .mp4, an iPhone metadata track), the cut is retried with only the video
  and audio, and the "Saved" message says so.
- Clip names count In and Out from the first frame, as the app shows them
  (MPEG-TS clocks often start at 1.4 s or later).
- Otherwise the export re-encodes with **NVENC** (h264, hevc, or av1) to MP4.
  Cut points are frame-accurate. Audio is copied when MP4-compatible,
  otherwise converted to AAC. Quality is controlled by the CQ value
  (lower = better; default 18, 18–24 is typical).
- The export dialog suggests a file name that is not taken yet, asks before
  replacing an existing file, and refuses to write over the source video
  (also when the path differs only in letter case). The clip is written as
  `<name>.partial<ext>` first and only replaces the existing file once it is
  complete, so Cancel or a failed export leaves the old file as it was.
- The NVENC options also include a **Frame rate** box, which defaults to
  **24**. "Same as source" keeps the original timing; picking or typing a rate
  (24, 30, 60, 24000/1001, 48, ...) resamples the clip by duplicating or
  dropping frames. NTSC presets use exact fractions, so 23.976 is really
  24000/1001. Audio is unaffected. With Fixed length and a
  [video model](#frames-for-a-video-model), the box is fixed to the model's
  rate.

### Quick export

**Quick export** (Ctrl+Shift+E) skips the dialog. It exports the current
selection (In/Out marks or the fixed-length box), or the **whole video** when
nothing is selected, straight to the output folder using the default NVENC
settings from Preferences (out of the box: H.264, CQ 18, preset p5, 24 fps,
audio copied when MP4-compatible). With Fixed length and a
[video model](#frames-for-a-video-model), the model's rate and frame count are
used instead of the frame rate setting. The current rotation, flip, crop, scale,
colour match and distortion repair are applied. It re-encodes unless the Quick
export tab in Preferences allows lossless cuts and the clip qualifies. Progress
and a Cancel button appear in the status bar (Cancel deletes the partial file),
the file is named like a normal export (`_clip_full` for the whole video), and
an existing name gets a numeric suffix rather than being overwritten.

Note on lossless cuts: audio packets do not line up exactly with video
keyframes, so a lossless clip may begin with a few milliseconds of audio
before the first video frame. A/V sync is preserved.

NVENC exports write a keyframe every second so the clips step and cut cleanly
when opened again. They seek the source to the keyframe before the cut and
trim precisely on the output side, so a copied audio track contains only the
clip's audio. (Trimming on the input side alone keeps every audio packet from
the keyframe onward, hidden by an edit list, and players such as MPC-HC and
Windows Explorer then report the clip as far longer than it is.) If you have
clips exported before this fix, this repairs one without touching the video:

    ffmpeg -i clip.mp4 -map 0 -c:v copy -c:a aac -b:a 192k -movflags +faststart clip_fixed.mp4

## Layout

- `simplecut/probe.py` — ffprobe wrapper, keyframe list
- `simplecut/decoder.py` — PyAV frame-accurate decode/seek/step
- `simplecut/playlist.py` — the videos that Next video and Previous video step
  through
- `simplecut/timeline.py` — timeline widget (marks, fixed-length box)
- `simplecut/cropview.py` — video preview with interactive crop box
- `simplecut/export.py` — ffmpeg command builder + async job
- `simplecut/framegrid.py` — the video models' frame rates and valid frame
  counts
- `simplecut/fill.py` — Fill with clips: where the clips start, and its dialog
- `simplecut/joins.py` — joined recordings: finding the parts of a file and the
  copy with one continuous clock
- `simplecut/scenes.py` — scene-cut detection: the scan, picking cuts, storage
- `simplecut/waveform.py` — the sound waveform: reading the envelope, its
  storage and the strip under the timeline
- `simplecut/npzcache.py` — per-video result files shared by scene cuts and
  the waveform (tied to the file's size and date)
- `simplecut/cliplist.py` — the clip list: entries, their per-video storage,
  the background batch export and the list panel
- `simplecut/app.py` — main window and export dialog
- `simplecut/defaults.py` — stored preferences and the Preferences window
- `simplecut/theme.py` — RulZ name, logo assets and the dark and light themes
- `simplecut/assets/` — logo, icon and theme images
- `packaging/` — Windows release build script and the notices shipped in the zip
- `simplecut/colormatch.py` — skin-tone matching maths and dialog
- `simplecut/repair/` — Distortion repair: `core/` and `ui/` are copies of RulZ
  Image Distortion Repair's modules (same file names), `window.py` the
  adjustments window, `pipeline.py` applies saved adjustments to frames,
  `export.py` the decode → correct → encode export

## License

The source code is released under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License. All rights are
reserved. The logo files are `simplecut/assets/logo_dark.png`,
`simplecut/assets/logo_light.png` and `simplecut/assets/icon256.png`. They
may not be reused in other projects. If you fork or redistribute this
project, remove or replace the RulZ branding. See
[simplecut/assets/LOGO-NOTICE.md](simplecut/assets/LOGO-NOTICE.md).
