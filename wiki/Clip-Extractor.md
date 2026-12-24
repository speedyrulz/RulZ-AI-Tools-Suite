# RulZ Simple Video Clip Extractor

A small Windows app for cutting **frame-accurate clips** out of videos. Step frame by frame or keyframe by keyframe, mark a start and an end (or pick a fixed length), and export either a **lossless** copy or a re-encode with **NVIDIA NVENC**. Lens, perspective and horizon fixes from RulZ Image Distortion Repair can be applied to every clip and frame you export.

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/main-dark.png" alt="RulZ Simple Video Clip Extractor, dark theme" width="800">

## Start here

| I want to... | Go to |
| --- | --- |
| Install the app | [Installation](Clip-Extractor-Installation) |
| Cut my first clip in a minute | [Quick Start](Clip-Extractor-Quick-Start) |
| Look up a key | [Keyboard Shortcuts](Clip-Extractor-Keyboard-Shortcuts) |

## User guide

- [Playback and Marks](Clip-Extractor-Playback-and-Marks): stepping, keyframes, In/Out, saving a frame
- [Fixed-Length Clips](Clip-Extractor-Fixed-Length-Clips): pick a clip by length and slide it along the timeline, or by the frame count a video model takes
- [Exporting](Clip-Extractor-Exporting): lossless vs NVENC, Quick export, frame rate, file names, every frame as PNG
- [Clip List](Clip-Extractor-Clip-List): mark several clips, or fill scenes with back-to-back clips, then export them all in one go
- [Scene Cuts](Clip-Extractor-Scene-Cuts): find where the shots change, jump between them, list every scene
- [Sound Waveform](Clip-Extractor-Sound-Waveform): see speech, claps and silence under the timeline
- [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip)
- [Colour Matching](Clip-Extractor-Colour-Matching): match a person's skin tone to a reference photo
- [Distortion Repair](Clip-Extractor-Distortion-Repair): straighten lens distortion, leaning lines and tilted horizons in every export
- [Preferences and Themes](Clip-Extractor-Preferences-and-Themes)

## Help

- [Troubleshooting](Clip-Extractor-Troubleshooting)
- [Building from Source](Clip-Extractor-Building-from-Source)

## Recent versions

| Version | What changed |
| --- | --- |
| 1.17.0 | **Next and previous video:** **File > Next video** (**Ctrl+Page Down**) and **Previous video** (**Ctrl+Page Up**) step through the videos of the folder, or through the files you dropped on the window; see [Playback and Marks](Clip-Extractor-Playback-and-Marks#next-and-previous-video). New **Loop** button (**P**) plays the clip box, the marked range or the whole video over and over; see [Loop](Clip-Extractor-Playback-and-Marks#loop). |
| 1.16.0 | **Change a listed clip:** right-click it in the [Clip List](Clip-Extractor-Clip-List#change-a-listed-clip), choose **Load this clip's settings**, change what you need, then **Replace with current selection**. Files already saved are kept. New **Settings > Keep crop and length for the next video** (off by default) carries the crop box, "Scale to" size and [Fixed length](Clip-Extractor-Fixed-Length-Clips) to the next video, not rotation, flip, colour match or distortion repair; see [Crop](Clip-Extractor-Crop-Rotate-and-Flip#keep-the-crop-for-the-next-video). |
| 1.15.0 | **Frames for a video model:** with [Fixed length](Clip-Extractor-Fixed-Length-Clips#frames-for-a-video-model) on, pick Wan 2.2, LTX, MiniMax H3 or your own rate, and each clip is exported with exactly a frame count that model takes, at its frame rate. New [Fill with clips](Clip-Extractor-Clip-List#fill-with-clips) (**Ctrl+Shift+F**) adds back-to-back clips of that length over every scene, the marked range or the whole video. |
| 1.14.6 | [Re-encoded and repaired clips](Clip-Extractor-Exporting) from H.264 and HEVC videos need less graphics memory on computers whose processor has 8 or more threads: up to about 100 MB less for a 4K video, 200 MB in 10-bit. The clips and the export speed stay the same. |
| 1.14.5 | Needs less memory, from a memory audit; clips and pictures come out the same. **[Distortion Repair](Clip-Extractor-Distortion-Repair):** exporting a 4K clip with the Miniature effect needs about a third less memory at its peak, and an export gives its memory back when it is done. **[Colour match](Clip-Extractor-Colour-Matching):** opening a large photo in another colour space, such as Display P3 from an iPhone, takes half the memory. Reading long videos, finding scene cuts, checking joined recordings and drawing the sound wave need less too. |
| 1.14.4 | [Re-encoded clips](Clip-Extractor-Exporting), PNG frames and repaired clips that start between two keyframes are written sooner: the frames before In are dropped before the colour match, scaling and other picture steps instead of after them. In a test with a short, colour-matched 4K clip starting 6 seconds after a keyframe this took a quarter of the time. The clips come out the same. |
| 1.14.3 | Faster, from a speed audit; pictures come out the same. **[Distortion Repair](Clip-Extractor-Distortion-Repair):** the Miniature effect needs about half the time or less per frame and the preview's sharp picture and repaired exports start sooner, because the work is spread over the processor's cores; frames turned or mirrored after the repair are handled several times faster. **[Colour match](Clip-Extractor-Colour-Matching):** opening it again with the same reference photo no longer reads the photo again, which could freeze the app for most of a second with a large one. |
| 1.14.2 | Faster and lighter, from a speed audit; clips and pictures come out the same. **Memory:** opening another video, switching [Fixed length](Clip-Extractor-Fixed-Length-Clips) off or closing the [Distortion Repair](Clip-Extractor-Distortion-Repair) window gives the memory back at once (it could grow by hundreds of MB before). **Smoother:** dragging along the timeline no longer draws a frame that is on screen already, the strength slider of the [colour match](Clip-Extractor-Colour-Matching) reacts several times faster on large samples, Distortion Repair no longer renders the same preview twice, and long [clip lists](Clip-Extractor-Clip-List) update faster during an export. **Exports:** clips that are rotated or mirrored and saved at a lower frame rate need less work, and PNG frames of several clips with the same distortion repair start sooner. |
| 1.14.1 | Fixes from an audit. **Wrong frames:** [lossless cuts](Clip-Extractor-Exporting) no longer end with the frame at Out because of a rounding error, or start a few keyframes early in WMV and OGV files; changing the frame rate no longer lets in the frame at Out; H.264 in AVI and WMV files without B-frames is no longer one frame late; [fixed-length clips](Clip-Extractor-Fixed-Length-Clips) from MKV, WebM and FLV hold exactly their frames; the last frame of `.mpg`, AVI and FLV files can be reached and marked; videos with a variable frame rate play and cut at their real frame times. **[Distortion Repair](Clip-Extractor-Distortion-Repair):** Redo no longer crashes the app, automatic crop leaves no black corners, a custom crop ratio is no longer upside down and a fixed ratio no longer cuts off more than it must, so the crop of an earlier preset can come out a little different. Lossless clips from `.m4v`, `.tp`, `.divx` and other rarer types can be saved, a damaged spot no longer stops playback or empties the waveform, and a clip list on a drive that is unplugged is kept. Plus many smaller fixes in cropping, rotating, scaling, typed lengths and file names. |
| 1.14.0 | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| 1.13.4 | Ready for newer versions of Qt, which draws the app's windows: the mirrored preview uses the current call. Nothing changes in how the app works. |
| 1.13.3 | Ready for newer versions of PyAV, the library that reads the video. Nothing changes in how the app works. |
| 1.13.2 | [Lossless clips](Clip-Extractor-Exporting) shorter than about 0.13 seconds from MKV, FLV and AVI files no longer fail to export. In FLV and AVI files with keyframes only a few frames apart, a lossless clip no longer starts at the next keyframe. |
| 1.13.1 | [Lossless cuts](Clip-Extractor-Exporting) from AVI files (H.264, HEVC, Xvid and DivX) and from `.mpg` and `.vob` files no longer lose the last few frames. Such an AVI clip can end with one extra frame, the one at Out. Xvid files no longer list false keyframes. |
| 1.13.0 | Several recordings joined into one `.mpg`, `.vob`, `.ts` or `.m2ts` file: the app offers to save a [fixed copy](Clip-Extractor-Troubleshooting#the-app-says-a-file-is-several-recordings-joined-together) whose time runs on without jumps, so every picture can be reached and clips keep all their frames. The original is never changed. |
| 1.12.3 | Re-encoded clips with sound from `.mpg` and `.vob` files keep their last frames and start on the right one. Joined recordings, where the time jumps inside the file, are exported as before. |
| 1.12.2 | Re-encoded clips, [every frame as PNG](Clip-Extractor-Exporting#every-frame-as-png) and [Distortion Repair](Clip-Extractor-Distortion-Repair) exports no longer lose frames at the start, or come out without a picture. It happened with HEVC and some H.264 in `.ts` and `.m2ts` files, mostly at 30 fps or less, and with clips near the start of FLV and AVI files. |
| 1.12.1 | [Lossless cuts](Clip-Extractor-Exporting#when-is-lossless-available) keep the last frames before Out in video with open GOPs (x265's default, MPEG-2, some H.264); 1 to 4 of them, or more, used to be lost. MP4 and MOV clips end exactly at Out; MKV, TS and other types end with one extra frame, and the dialog says so. A lossless cut of an HEVC `.ts` file no longer starts one keyframe late. |
| 1.12.0 | New [every frame as PNG](Clip-Extractor-Exporting#every-frame-as-png): **Ctrl+P** (or the **Frames as PNG** button) writes every frame of the selection as a PNG into a new folder, numbered by the frame's place in the video, with the same rotation, flip, crop, scale, colour match and distortion repair as a clip export. In the [Clip List](Clip-Extractor-Clip-List), right-click clips and choose **Export frames as PNG** to do this for each of them. The app asks first, showing the frame count, a rough size and a warning when the drive is too full. |
| 1.11.2 | Saved [Distortion Repair](Clip-Extractor-Distortion-Repair) settings (presets, clip list entries, last used) are checked for a well-formed reshape grid: a grid of the wrong shape or with a blank point is refused with a message, and the grid size always follows the saved points, so the Reshape tool no longer drops a loaded warp. |
| 1.11.1 | The [Distortion Repair](Clip-Extractor-Distortion-Repair) window no longer freezes: **Show original** draws the unadjusted frame in the background, and Save or Cancel closes at once instead of waiting for a render that is still running (up to 10 s before). |
| 1.11.0 | Fixes and speed-ups from an audit. [Exporting](Clip-Extractor-Exporting) over an existing file now writes `<name>.partial<ext>` first, so Cancel or a failed export leaves the old file as it was (it used to be deleted or broken). An unreadable clip list is kept as `.old` instead of being overwritten, wheel changes on repair sliders can be undone, and bad numbers in a repair preset can no longer hang the app. The window opens sooner when old cache entries point at a network share that is offline. Colour-matched 4K preview plays at about 58 frames a second instead of 39, scene scans of 1080p video are about 1.6x faster, and a second repair export with the same settings starts at once. |
| 1.10.0 | New look: the same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, scissors. |
| 1.9.0 | New [Sound Waveform](Clip-Extractor-Sound-Waveform) under the timeline: the sound of 8 seconds around the playhead, zoomed with the mouse wheel, with In/Out, the clip box and scene cuts on it; click or drag to seek, **W** hides it. [Distortion Repair](Clip-Extractor-Distortion-Repair) exports are about three times faster (4K: about 28 frames a second instead of 8). |
| 1.8.0 | New [Scene Cuts](Clip-Extractor-Scene-Cuts): **X** reads the video once in the background and marks every hard cut between shots on the timeline; the result is kept for the next time the video is opened. **Page Up** / **Page Down** jump between cuts, **Shift+X** marks the scene under the playhead, and **Ctrl+Shift+X** puts every scene (or every scene between In and Out) in the clip list. With Fixed length on, the cut keys move the clip box, and adding scenes gives one clip of that length per scene that is long enough. Steady camera movement and camera flashes are not taken for cuts; the sensitivity (Low, Normal, High) can be changed at once without reading the video again. |
| 1.7.0 | New [Clip List](Clip-Extractor-Clip-List): **A** adds the current selection to a list beside the video, with its rotation, flip, crop, scale, colour match and distortion repair as they are at that moment. **Ctrl+Shift+A** exports every listed clip that is not saved yet, one after another in the background, with the Quick export settings. A failed clip does not stop the rest, Cancel keeps the clips not written yet, and the list comes back when the video is opened again. A strip above the timeline shows where the listed clips are. |

<details>
<summary>Older versions</summary>

| Version | What changed |
| --- | --- |
| 1.6.0 | [Fixed length](Clip-Extractor-Fixed-Length-Clips) shows two views: the normal view on the left and the last frame of the selected clip on the right, so you see where the clip ends without moving the playhead. Picking a crop aspect now grows the crop box to the largest one of that shape that fits the frame, next to where the box was, instead of shrinking it. |
| 1.5.0 | Audit fixes. Fixed-length clips no longer take in the frame you press **O** on, or come out a frame short at the end of a video. In or Out alone exports to the end or from the start, as the timeline shows. A rotated lossless cut of a `.ts`/`.mts`, AVI or FLV file is saved as MKV, which keeps the rotation (an AVI with B-frames is re-encoded instead). Lossless cuts into a format that can't hold a subtitle or data track keep the video and audio. The end of MKV files whose audio runs longer than the video is right, for files made by ffmpeg and by mkvmerge. Playback with sound is smoother. Frame PNGs save in the background. Cancel stops a distortion-repair export at once. That export is up to 7x faster when the corrected picture has empty areas, and the miniature effect is 2-6x faster. Also: keyframe stepping waits for the keyframe scan, re-opening a file keeps its sound, a file that fails to open leaves the open video as it was, damaged stored preferences fall back to the defaults, and an unusable adjustments file is refused when loaded. |
| 1.4.0 | New [Distortion Repair](Clip-Extractor-Distortion-Repair) window (**D**): the lens, volume, perspective, reshape, horizon, crop and miniature adjustments of RulZ Image Distortion Repair, saved once and applied to the preview, frame PNGs and every export. Adjustments can be saved to a file or reused from the last video. |
| 1.3.0 | Lands on the exact frame in camcorder `.ts` files and HEVC video; lossless MKV, FLV and AVI cuts start where you marked them; AVI keyframes show up; preview colours match video players; videos open at once while keyframes are found in the background; dragging on 4K is much smoother; colour-matched 4K exports are faster; the Export dialog no longer replaces an earlier clip without asking. |
| 1.2.0 | Stepping back a frame is nearly instant; NVENC exports decode on the GPU; cancelling an export deletes the half-written file without an error; if FFmpeg can't start you're told instead of the window locking up. |
| 1.1.0 | A Light look next to the Dark one, and a *Choose your look* window on first launch. |

</details>

## Links

- [Latest release](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) (Windows zip)
- [Source code](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-simple-video-clip-extractor)
- [Report a problem](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)

The source code is MIT licensed. The RulZ name and logo are not; see the [license section of the README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-simple-video-clip-extractor/README.md#license).
