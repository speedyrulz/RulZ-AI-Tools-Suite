# Playback and Marks

## Moving around

Arrow keys step a frame, Shift+arrows jump to keyframes, Space plays and pauses.

<details>
<summary>Show all the controls</summary>

| Control | What it does |
| --- | --- |
| Left / Right | One frame back / forward |
| Shift+Left / Shift+Right | Previous / next **keyframe** |
| Home / End | First / last frame |
| Space | Play / pause (on the last frame, plays from the start) |
| P | Loop on / off |
| Ctrl+Page Down / Ctrl+Page Up | [Next / previous video](#next-and-previous-video) |
| Click or drag the timeline | Scrub |

The readout shows the time, the frame number, and a red **● keyframe** tag whenever the current frame is a keyframe. Light ticks on the timeline are the keyframes.

The status bar shows the video's size, frame rate, codec, keyframe count and audio codec.

A video shows as soon as it opens. Its keyframes are found in the background, which takes about a second per 400 MB; until then the status bar says **finding keyframes…**, the keyframe buttons are greyed out, and keyframe stepping and Lossless export wait for it.

Since 1.19.4 the result is kept, so there is no wait when you open the same video again. Recordings joined into one file, H.264 or HEVC in AVI, and files that don't say where their picture ends (a recording that was cut off, for example) are scanned every time.

Stepping is frame-accurate, including in camcorder `.ts` files and HEVC video. Stepping backwards re-decodes from the previous keyframe, which is fast for normal videos but can take a moment on footage with very long gaps between keyframes.

On video where jumping to an exact frame is slow (typically 4K), dragging along the timeline shows the nearest earlier keyframe while the mouse moves, and the exact frame as soon as you let go. Smaller videos stay exact while you drag.

The preview converts colours the way video players do (using the video's own colour standard, and the HD standard for untagged HD video), so reds and skin tones look the same as in your player.

</details>

## Sound

Playback has sound. The speaker button mutes (**M**) and the slider sets the volume; both are remembered. During playback the audio is the master clock and the picture follows it, so they stay in sync. Videos with no audio track play against a normal clock. Stepping and scrubbing are silent.

To save the sound of a selection as a WAV file, use **File > Save sound as WAV**. See [Exporting](Clip-Extractor-Exporting#save-the-sound-as-wav).

## Loop

The **Loop** button beside the speaker button (**P**) plays a range over and over. It is remembered.

- With Fixed length on, it loops the clip box.
- Otherwise it loops from In to Out. In alone loops to the end of the video, Out alone from the start.
- With nothing marked it loops the whole video.

The last frame shown is the last frame of the clip (the Out frame is not part of it). Play starts at the start of the range if the playhead is outside it or on its last frame. If you move the box or the marks while it plays, the loop follows at once. A range of one frame does not loop.

## Marking a clip

- **Mark In (I)** is the **first frame** of the clip.
- **Mark Out (O)** is **exclusive**: the clip ends just before the Out frame.
- Pressing O on the very last frame includes it (Out becomes the end of the video).
- **In or Out alone** exports what the timeline shades: In alone runs to the end of the video, Out alone from the start.
- **Clear** removes both marks.

The In and Out labels say `● K` when a mark sits on a keyframe. When both marks are on keyframes (or at the very start or end of the file) the clip can be exported **losslessly**. See [Exporting](Clip-Extractor-Exporting).

The marked range is shaded red on the timeline, with a white IN marker (black in the Light look) and a red OUT marker.

> Exclusive Out is deliberate. A keyframe starts a new group of pictures, so ending a clip *before* it gives a clean lossless cut with no leftover frames.

## Saving a single frame

Press **S** (or the **Save frame PNG** button) to save the current frame at full resolution, with no dialog.

- **Where:** straight to your output folder.
- **Name:** `<video>_<timecode>_f<frame>.png`, plus `_repair` with distortion repair on and `_crop` with a crop.
- **Name already taken:** it gets `_1`, `_2`... rather than being overwritten.
- **In the background:** the app stays responsive on 4K frames, and the status bar shows where the PNG went once it is saved.

Rotation, flip, crop, scale, colour matching and distortion repair are all applied to the PNG, so it matches what you see.

## Opening and closing

- **Ctrl+O** or drag-and-drop opens a video.
- A new video starts without your crop and Fixed length, unless **Settings > Keep crop and length for the next video** is on. See [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip#keep-the-crop-for-the-next-video).
- **File > Close video** (Ctrl+W) unloads it and clears marks, crop, selection, rotation, flip, colour match and distortion repair.
- **File > Open last export** (Ctrl+Shift+O) closes the current video and opens the most recent file you exported. It is remembered between runs. The menu item and the **Open last export** button are greyed out when there is no export yet or the file has been moved or deleted.

## Next and previous video

**File > Next video** (**Ctrl+Page Down**) and **File > Previous video** (**Ctrl+Page Up**) step through the videos without the Open dialog.

- **Which videos:** those in the folder of the open video (not in subfolders), in the order Explorer shows them, so `clip2` comes before `clip10`.
- **Drop two or more files, or a folder,** on the window to step through just those. Files that are not videos are left out; nothing else is, also not the app's own exports.
- **Left out when you opened a file:** unfinished files of the app and its own exports (such as `holiday_clip_full.mp4` next to `holiday.mp4`). If you open an export yourself, exports are in the list too.
- A [fixed copy](Clip-Extractor-Troubleshooting#the-app-says-a-file-is-several-recordings-joined-together) takes the place of its original.
- The title shows where you are, for example `(12 of 40)`. At the first or last video the status bar says so; the list does not wrap around.
- A file that can't be opened is passed over, and the status bar says which.
- **Keep crop and length for the next video** works here too, and an export that is running goes on.

## See also

- [Fixed-Length Clips](Clip-Extractor-Fixed-Length-Clips) for picking a clip by duration instead of two marks
- [Keyboard Shortcuts](Clip-Extractor-Keyboard-Shortcuts)
